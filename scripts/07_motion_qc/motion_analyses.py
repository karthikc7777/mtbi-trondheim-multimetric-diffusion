#!/usr/bin/env python3
"""
comment6_motion.py - head motion and data quality (reviewer comment 6)

Motion measures come from the eddy QC reports (eddy_quad), one row per scan:
  avg_total_motion     mean absolute displacement (mm)
  avg_relative_motion  mean volume-to-volume displacement (mm)
  Outlier_Percentage   % of slices replaced as outliers by eddy

Parts
  A  QC exclusions by group (Fisher exact) and by reason
       (>5% outlier slices; mean absolute motion > Q3 + 1.5 IQR)
  B  Motion in the ANALYSED scans: mTBI vs controls per time point
       (Mann-Whitney U, rank-biserial r) + mixed model of log motion
       ~ group * time + (1 | participant)
  C  Motion vs GOSE within mTBI (3-month and 12-month GOSE)
  D  Composite-GOSE associations with and without motion adjustment
       (logistic regression, GOSE <= 7 as the event, composite per SD)
  E  Cross-sectional ROI group differences (same OLS as comment 2) with and
       without motion covariates, on the identical sample

Group coding in the inputs: -1 = mTBI, 1 = control.
GOSE_bin / GOSE_12m_bin: 1 = GOSE 8, 0 = GOSE <= 7.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
R = "/path/to/mTBI_Trondheim"
N = R + "/normative_modelling_baseline_forward_crosssectional_MRupdate"
ap.add_argument("--qc-dir", type=Path, required=True,
                help="folder with 00-admission/, 03-months/, 12-months/ QC subfolders")
ap.add_argument("--roi-dir", type=Path, default=Path(R + "/normative_modelling_crosssectional_inputs_MRupdate"),
                help="folder with crosssectional_roi_means_{FA,FWFA,FD}.csv (analysis sample + covariates)")
ap.add_argument("--roi-dir-md", type=Path, default=Path(R + "/normative_modelling_crosssectional_inputs_MRupdate_MD_FWMD"))
ap.add_argument("--dm-gose3", type=Path, nargs="+", required=True,
                help="design matrices holding GOSE_bin (3-month GOSE)")
ap.add_argument("--dm-gose12", type=Path, nargs="+", required=True,
                help="design matrices holding GOSE_12m_bin")
ap.add_argument("--composites", type=Path,
                default=Path(N + "/secondary_composite_GOSE_3m_72h_3m/composite_robustness_subject_scores.csv"))
ap.add_argument("--roi-set", default="allROI_per_metric")
ap.add_argument("--outdir", type=Path, default=Path(N + "/comment6_motion"))
args = ap.parse_args()
args.outdir.mkdir(parents=True, exist_ok=True)

TPS = ["00-admission", "03-months", "12-months"]
TPL = {"00-admission": "72 h", "03-months": "3 m", "12-months": "12 m"}
MOT = ["avg_total_motion", "avg_relative_motion", "Outlier_Percentage"]
MOTL = {"avg_total_motion": "Mean absolute motion (mm)",
        "avg_relative_motion": "Mean relative motion (mm)",
        "Outlier_Percentage": "Outlier slices (%)"}
COVS = ["age_z", "age2_z", "sex_binary", "MR_update"]
nid = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
TP_ALIAS = {"72h": "00-admission", "72 h": "00-admission", "admission": "00-admission", "baseline": "00-admission",
            "3m": "03-months", "3 m": "03-months", "3months": "03-months",
            "12m": "12-months", "12 m": "12-months", "12months": "12-months"}
norm_tp = lambda s: s.astype(str).str.strip().map(lambda v: TP_ALIAS.get(v.lower(), v))
M_ALIAS = {"FW-FA": "FWFA", "FA_fwe": "FWFA", "FAFWE": "FWFA"}
out_rows = {}


def save(name, df):
    df.to_csv(args.outdir / f"{name}.csv", index=False)
    out_rows[name] = df


def rank_biserial(x, y):
    """r = 2U/(n1 n2) - 1 for x vs y (positive: x tends to be larger)."""
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    return 2 * u.statistic / (len(x) * len(y)) - 1, u.pvalue


def med_iqr(v):
    return f"{np.median(v):.3f} [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]"


# ------------------------------------------------------------------ inputs
qc = []
for tp in TPS:
    q = pd.read_csv(args.qc_dir / tp / "qc_with_outliers.csv")
    q["subject_id"] = nid(q["subject_id"]); q["timepoint"] = tp
    assert not q.subject_id.duplicated().any(), f"{tp}: duplicate QC rows"
    qc.append(q)
qc = pd.concat(qc, ignore_index=True)
for c in MOT + ["exclude", "exclude_gt_5pct", "avg_total_motion_outlier"]:
    assert c in qc.columns, f"QC file lacks {c}"

# exclusion rule check: exclude == (>5% outlier slices) OR (mean absolute motion IQR outlier)
rule = qc.exclude_gt_5pct.astype(bool) | qc.avg_total_motion_outlier.astype(bool)
mis = (rule != qc.exclude.astype(bool)).sum()
print(f"[check] exclusion = >5% outlier slices OR mean-absolute-motion IQR outlier: {mis} mismatches")
for tp in TPS:
    x = qc.loc[qc.timepoint.eq(tp), "avg_total_motion"]
    q1, q3 = x.quantile([.25, .75])
    print(f"        {TPL[tp]}: motion threshold Q3+1.5*IQR = {q3 + 1.5 * (q3 - q1):.3f} mm")

# analysis sample and covariates from the cross-sectional ROI inputs (FA file)
roi = {}
for m, d in [("FA", args.roi_dir), ("FWFA", args.roi_dir), ("FD", args.roi_dir),
             ("MD", args.roi_dir_md), ("FWMD", args.roi_dir_md)]:
    f = d / f"crosssectional_roi_means_{m}.csv"
    if f.is_file():
        x = pd.read_csv(f); x["subject_id"] = nid(x["subject_id"]); x["timepoint"] = norm_tp(x["timepoint"])
        roi[m] = x
assert "FA" in roi, "FA ROI file not found"
cov = (roi["FA"].dropna(subset=["groups"] + COVS)
       .groupby(["subject_id", "timepoint"])[["groups"] + COVS].first().reset_index())
cov["mTBI"] = cov.groups.eq(-1).astype(int)
assert set(cov.groups.unique()) == {-1, 1}, f"group codes {cov.groups.unique()}"

ana = cov.merge(qc[["subject_id", "timepoint"] + MOT + ["exclude"]], on=["subject_id", "timepoint"], how="left")
print("\n[sample] analysed scans per time point, and how many have QC motion values:")
for tp in TPS:
    a = ana[ana.timepoint.eq(tp)]
    print(f"   {TPL[tp]}: n = {len(a)} (mTBI {a.mTBI.sum()}, controls {(1 - a.mTBI).sum()}); "
          f"with QC = {a.avg_total_motion.notna().sum()}; QC-flagged 'exclude' in analysed sample = "
          f"{int(a.exclude.fillna(False).astype(bool).sum())}")
ana = ana.dropna(subset=MOT)

# outcomes
def load_outcome(paths, col):
    parts = []
    for p in paths:
        d = pd.read_csv(p); d["subject_id"] = nid(d["subject_id"])
        assert col in d.columns, f"{p} has no {col}"
        parts.append(d[["subject_id", col]].dropna())
    o = pd.concat(parts).drop_duplicates()
    bad = o.subject_id.duplicated(keep=False)
    assert not bad.any(), f"{col} disagrees across design matrices for {o[bad].subject_id.unique()[:10]}"
    return o.set_index("subject_id")[col]

g3 = load_outcome(args.dm_gose3, "GOSE_bin")
g12 = load_outcome(args.dm_gose12, "GOSE_12m_bin")
ana["poor3"] = 1 - ana.subject_id.map(g3)     # 1 = GOSE <= 7
ana["poor12"] = 1 - ana.subject_id.map(g12)

# ------------------------------------------------------------------ A: exclusions
qc_g = qc.copy()
qc_g["mTBI"] = qc_g["group"].str.lower().str.startswith("pat").astype(int)
rows = []
for tp in TPS:
    q = qc_g[qc_g.timepoint.eq(tp)]
    t = pd.crosstab(q.mTBI, q.exclude.astype(bool)).reindex(index=[1, 0], columns=[True, False], fill_value=0)
    orr, p = stats.fisher_exact(t.values)
    for lab, mask in [("any", q.exclude.astype(bool)),
                      (">5% outlier slices", q.exclude_gt_5pct.astype(bool)),
                      ("motion IQR outlier", q.avg_total_motion_outlier.astype(bool))]:
        rows.append(dict(timepoint=TPL[tp], reason=lab,
                         mTBI_excluded=int(mask[q.mTBI.eq(1)].sum()), mTBI_QCd=int(q.mTBI.eq(1).sum()),
                         ctl_excluded=int(mask[q.mTBI.eq(0)].sum()), ctl_QCd=int(q.mTBI.eq(0).sum()),
                         fisher_OR=orr if lab == "any" else np.nan, fisher_p=p if lab == "any" else np.nan))
A = pd.DataFrame(rows)
A["mTBI_pct"] = 100 * A.mTBI_excluded / A.mTBI_QCd
A["ctl_pct"] = 100 * A.ctl_excluded / A.ctl_QCd
save("A_exclusions_by_group", A)

# ------------------------------------------------------------------ B: group differences in motion
rows = []
for tp in TPS:
    a = ana[ana.timepoint.eq(tp)]
    for m in MOT:
        x, y = a.loc[a.mTBI.eq(1), m], a.loc[a.mTBI.eq(0), m]
        r, p = rank_biserial(x.values, y.values)
        rows.append(dict(timepoint=TPL[tp], measure=MOTL[m], n_mTBI=len(x), n_ctl=len(y),
                         mTBI=med_iqr(x), controls=med_iqr(y), rank_biserial_mTBI_vs_ctl=r, p=p))
B = pd.DataFrame(rows); B["q_BH_9"] = multipletests(B.p, method="fdr_bh")[1]
save("B_motion_by_group", B)

rows = []
for m in MOT:
    d = ana.copy()
    d["y"] = np.log(d[m] + (0.01 if m == "Outlier_Percentage" else 0))
    d["tp"] = pd.Categorical(d.timepoint, categories=TPS)
    fit = smf.mixedlm("y ~ mTBI * C(tp) + age_z + sex_binary + MR_update", d, groups=d["subject_id"]).fit(reml=True)
    full = smf.mixedlm("y ~ mTBI * C(tp) + age_z + sex_binary + MR_update", d, groups=d["subject_id"]).fit(reml=False)
    red = smf.mixedlm("y ~ mTBI + C(tp) + age_z + sex_binary + MR_update", d, groups=d["subject_id"]).fit(reml=False)
    lr = 2 * (full.llf - red.llf)
    rows.append(dict(measure=MOTL[m], n_scans=len(d), n_participants=d.subject_id.nunique(),
                     mTBI_main_ratio=np.exp(fit.params["mTBI"]), mTBI_main_p=fit.pvalues["mTBI"],
                     group_x_time_LR=lr, group_x_time_df=2, group_x_time_p=stats.chi2.sf(lr, 2),
                     **{f"time_{k.split('.')[-1].strip(']')}_ratio": np.exp(v) for k, v in fit.params.items()
                        if k.startswith("C(tp)") and ":" not in k}))
Bm = pd.DataFrame(rows)
save("B_motion_mixed_model", Bm)

# ------------------------------------------------------------------ C: motion vs GOSE (mTBI)
rows = []
for out, col, tps in [("3-month GOSE", "poor3", TPS[:2]), ("12-month GOSE", "poor12", TPS)]:
    for tp in tps:
        a = ana[ana.timepoint.eq(tp) & ana.mTBI.eq(1)].dropna(subset=[col])
        for m in MOT:
            x, y = a.loc[a[col].eq(1), m], a.loc[a[col].eq(0), m]
            r, p = rank_biserial(x.values, y.values)
            rows.append(dict(outcome=out, timepoint=TPL[tp], measure=MOTL[m], n_poor=len(x), n_good=len(y),
                             GOSE_le7=med_iqr(x), GOSE_8=med_iqr(y), rank_biserial_poor_vs_good=r, p=p))
CG = pd.DataFrame(rows)
CG["q_BH_family"] = CG.groupby("outcome").p.transform(lambda p: multipletests(p, method="fdr_bh")[1])
save("C_motion_by_GOSE", CG)

# ------------------------------------------------------------------ D: composite-GOSE with motion adjustment
comp = pd.read_csv(args.composites)
comp["subject_id"] = nid(comp["subject_id"]); comp["timepoint"] = norm_tp(comp["timepoint"])
comp["metric"] = comp["metric"].astype(str).replace(M_ALIAS)
comp = comp[comp.roi_set.eq(args.roi_set)]
assert len(comp), f"no composite rows with roi_set={args.roi_set}"
wide = comp.pivot_table(index=["subject_id", "timepoint"], columns="metric",
                        values="weighted_mean_aligned_z").reset_index()
dd = ana[ana.mTBI.eq(1)].merge(wide, on=["subject_id", "timepoint"], how="inner")
zs = lambda v: (v - v.mean()) / v.std(ddof=1)
rows = []
for out, col, tps in [("3-month GOSE", "poor3", TPS[:2]), ("12-month GOSE", "poor12", TPS)]:
    for tp in tps:
        for met in ["FA", "FWFA", "FD"]:
            a = dd[dd.timepoint.eq(tp)].dropna(subset=[col, met] + MOT).copy()
            a["comp"] = zs(a[met])
            for m in MOT[:2]:
                a[m + "_z"] = zs(a[m])
            a["out_pct_z"] = zs(np.log(a.Outlier_Percentage + 0.01))
            res = {}
            for lab, X in [("unadjusted", ["comp"]),
                           ("motion", ["comp", "avg_total_motion_z", "avg_relative_motion_z"]),
                           ("motion+outliers", ["comp", "avg_total_motion_z", "avg_relative_motion_z", "out_pct_z"])]:
                f = sm.Logit(a[col], sm.add_constant(a[X])).fit(disp=0)
                lo, hi = f.conf_int().loc["comp"]
                res[lab] = (f.params["comp"], lo, hi, f.pvalues["comp"])
            r = dict(outcome=out, timepoint=TPL[tp], metric=met.replace("FWFA", "FW-FA"),
                     n_poor=int(a[col].sum()), n_good=int((1 - a[col]).sum()))
            for lab, (b, lo, hi, p) in res.items():
                r[f"OR_{lab}"] = np.exp(b); r[f"CI_{lab}"] = f"[{np.exp(lo):.2f}, {np.exp(hi):.2f}]"; r[f"p_{lab}"] = p
            r["pct_change_logOR_motion"] = 100 * (res["motion"][0] - res["unadjusted"][0]) / res["unadjusted"][0]
            rows.append(r)
D = pd.DataFrame(rows)
for lab in ["unadjusted", "motion", "motion+outliers"]:
    D[f"q_{lab}"] = D.groupby("outcome")[f"p_{lab}"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
save("D_composite_GOSE_motion_adjusted", D)


# ------------------------------------------------------------------ D2: Cliff's delta on motion-residualised composites
def cliff(x, y):
    """delta = P(x > y) - P(x < y); x = GOSE <= 7, y = GOSE 8 (same orientation as Table S7A)."""
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    return 2 * u.statistic / (len(x) * len(y)) - 1, u.pvalue

rows = []
for out, col, tps in [("3-month GOSE", "poor3", TPS[:2]), ("12-month GOSE", "poor12", TPS)]:
    for tp in tps:
        for met in ["FA", "FWFA", "FD"]:
            a = dd[dd.timepoint.eq(tp)].dropna(subset=[col, met] + MOT).copy()
            Xm = sm.add_constant(a[["avg_total_motion", "avg_relative_motion"]])
            a["resid"] = a[met] - sm.OLS(a[met], Xm).fit().fittedvalues
            r = dict(outcome=out, timepoint=TPL[tp], metric=met.replace("FWFA", "FW-FA"),
                     n_poor=int(a[col].sum()), n_good=int((1 - a[col]).sum()))
            for lab, v in [("raw", a[met]), ("motion_resid", a["resid"])]:
                d_, p_ = cliff(v[a[col].eq(1)].values, v[a[col].eq(0)].values)
                r[f"delta_{lab}"] = d_; r[f"p_{lab}"] = p_
            rows.append(r)
D2 = pd.DataFrame(rows)
for lab in ["raw", "motion_resid"]:
    D2[f"q_{lab}"] = D2.groupby("outcome")[f"p_{lab}"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
save("D2_cliff_delta_motion_residualised", D2)

# ------------------------------------------------------------------ F: longitudinal group x time with time-varying motion
rows = []
for m in [k for k in ["FA", "FWFA", "FD"] if k in roi]:
    x = roi[m].merge(ana[["subject_id", "timepoint", "mTBI"] + COVS + MOT[:2]], on=["subject_id", "timepoint"],
                     how="inner", suffixes=("_roi", ""))
    x = x.dropna(subset=["value"])
    for r in sorted(x.roi.unique()):
        d = x[x.roi.eq(r)].copy()
        sd0 = d.loc[d.timepoint.eq("00-admission") & d.mTBI.eq(0), "value"].std(ddof=1)
        d["y"] = d["value"] / sd0
        d["tp"] = pd.Categorical(d.timepoint, categories=TPS)
        res = {}
        for lab, extra in [("base", ""), ("motion", " + avg_total_motion + avg_relative_motion")]:
            try:
                f = smf.mixedlm("y ~ mTBI * C(tp) + age_z + age2_z + sex_binary + MR_update" + extra,
                                d, groups=d["subject_id"]).fit(reml=True)
            except Exception as e:
                print(f"   [warn] {m} {r} {lab}: {e}"); res[lab] = None; continue
            res[lab] = f
        if res["base"] is None or res["motion"] is None:
            continue
        for k, lab in [("mTBI:C(tp)[T.03-months]", "3m-72h"), ("mTBI:C(tp)[T.12-months]", "12m-72h")]:
            rows.append(dict(metric=m.replace("FWFA", "FW-FA"), roi=r, contrast=lab,
                             DID_base=res["base"].params[k], p_base=res["base"].pvalues[k],
                             DID_motion=res["motion"].params[k], p_motion=res["motion"].pvalues[k]))
F = pd.DataFrame(rows)
F["q_base"] = F.groupby(["metric", "contrast"]).p_base.transform(lambda p: multipletests(p, method="fdr_bh")[1])
F["q_motion"] = F.groupby(["metric", "contrast"]).p_motion.transform(lambda p: multipletests(p, method="fdr_bh")[1])
F["pct_change"] = 100 * (F.DID_motion - F.DID_base) / F.DID_base.abs()
save("F_longitudinal_DID_motion_adjusted", F)

# ------------------------------------------------------------------ E: ROI group differences +/- motion
def ols_d(Y, X):
    XtX = np.linalg.inv(X.T @ X); beta = XtX @ X.T @ Y; res = Y - X @ beta
    dof = X.shape[0] - X.shape[1]; s = np.sqrt((res ** 2).sum(0) / dof)
    t = beta[1] / (s * np.sqrt(XtX[1, 1]))
    return beta[1] / s, 2 * stats.t.sf(np.abs(t), dof)

rows = []
for m, x in roi.items():
    for tp in TPS:
        Y = x[x.timepoint.eq(tp)].pivot(index="subject_id", columns="roi", values="value")
        c = ana[ana.timepoint.eq(tp)].set_index("subject_id")
        ids = Y.index.intersection(c.index)
        Y, c = Y.loc[ids], c.loc[ids]
        ctl = c.groups.eq(1).astype(float).values
        base = [k for k in COVS if c[k].nunique() > 1]
        for lab, cv in [("base", base), ("motion", base + ["avg_total_motion", "avg_relative_motion"])]:
            X = np.column_stack([np.ones(len(c)), ctl, c[cv].values.astype(float)])
            for j, r in enumerate(Y.columns):
                ok = Y[r].notna().values
                d, p = ols_d(Y[r].values[ok][:, None], X[ok])
                rows.append(dict(metric=m, timepoint=TPL[tp], roi=r, model=lab, n=int(ok.sum()), d_adj=d[0], p=p[0]))
E = pd.DataFrame(rows)
E["q_BH"] = E.groupby(["metric", "timepoint", "model"]).p.transform(lambda p: multipletests(p, method="fdr_bh")[1])
Ew = E.pivot_table(index=["metric", "timepoint", "roi"], columns="model", values=["d_adj", "p", "q_BH"]).reset_index()
Ew.columns = ["_".join(c).strip("_") for c in Ew.columns]
save("E_roi_group_d_motion_adjusted", Ew)

# ------------------------------------------------------------------ summary
pd.set_option("display.width", 220, "display.max_columns", 30)
print("\n=== A. QC exclusions by group ===")
print(A.round(3).to_string(index=False))
print("\n=== B. Motion in analysed scans, mTBI vs controls ===")
print(B.round(3).to_string(index=False))
print("\n=== B. Mixed model (log motion) ===")
print(Bm.round(3).to_string(index=False))
print("\n=== C. Motion vs GOSE (mTBI) ===")
print(CG.round(3).to_string(index=False))
print("\n=== D. Composite-GOSE, OR per SD (GOSE<=7 as event) ===")
print(D[["outcome", "timepoint", "metric", "n_poor", "n_good", "OR_unadjusted", "p_unadjusted",
         "OR_motion", "CI_motion", "p_motion", "q_motion", "OR_motion+outliers", "p_motion+outliers",
         "pct_change_logOR_motion"]].round(3).to_string(index=False))
sig = Ew[(Ew.q_BH_base < 0.05) | (Ew.q_BH_motion < 0.05)]
print("\n=== E. ROI group effects with q < 0.05 in either model (d > 0 = higher in controls) ===")
print(sig.round(3).to_string(index=False) if len(sig) else "none")
print(f"\nmax |d_motion - d_base| across all {len(Ew)} ROI tests: {(Ew.d_adj_motion - Ew.d_adj_base).abs().max():.3f}")

print("\n=== D2. Cliff's delta (GOSE<=7 minus GOSE 8): raw vs motion-residualised composites ===")
print(D2.round(3).to_string(index=False))
print("\n=== F. Longitudinal mTBI x time DID (control-SD units at 72 h; negative = mTBI lower relative to controls) ===")
top = F.sort_values("p_base").groupby(["metric", "contrast"]).head(3)
print(top.round(3).to_string(index=False))
print(f"   ROI x contrast tests: {len(F)}; median |pct change| in DID with motion: {F['pct_change'].abs().median():.1f}%;"
      f" q<0.05 base {int((F.q_base<0.05).sum())}, motion {int((F.q_motion<0.05).sum())}")
print(f"[saved] {args.outdir}")
