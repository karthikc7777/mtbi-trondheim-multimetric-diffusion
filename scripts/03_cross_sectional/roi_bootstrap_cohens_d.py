#!/usr/bin/env python3
"""
comment2_roi_bootstrap_d.py  (v2, with validation checks)
=========================================================
Participant-level cross-sectional ROI group comparisons, replacing the
spatial-SE hierarchical meta-model (Supplementary S2.1 / Table S5).

For each metric (FA, FWFA, FD, MD, FWMD) x time point x JHU ROI:
  value ~ group + age_z + age2_z + sex_binary + MR_update        (OLS)
  d_adj  = beta_group / residual SD  (covariate-adjusted standardised group
           difference; group = 1 for controls, so d_adj > 0 = higher in controls)
  p      = OLS t-test of beta_group;  q = BH-FDR across 43 ROIs per metric x time point
  95% CI = participant-level bootstrap (participants resampled within group,
           covariate model refitted in each resample), percentile intervals

Run:
  python comment2_roi_bootstrap_d.py --control-code <value of 'groups' for controls>
  [--compare-csv /path/WHOLE_ROI_CROSSSECTIONAL_D_387.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/path/to/mTBI_Trondheim")
ap.add_argument("--control-code", type=float, required=True)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=2028)
ap.add_argument("--compare-csv", default=None, help="Optional unadjusted whole-ROI d CSV for a sanity check")
args = ap.parse_args()

METRICS = ["FA", "FWFA", "FD", "MD", "FWMD"]
TPS = ["00-admission", "03-months", "12-months"]
N_ROI = 43
COVS = ["age_z", "age2_z", "sex_binary", "MR_update"]

root = Path(args.root)
out = root / "COMMENT2_participant_bootstrap"; out.mkdir(exist_ok=True)
d1 = root / "normative_modelling_crosssectional_inputs_MRupdate"
d2 = root / "normative_modelling_crosssectional_inputs_MRupdate_MD_FWMD"
files = {"FA": d1 / "crosssectional_roi_means_FA.csv", "FWFA": d1 / "crosssectional_roi_means_FWFA.csv",
         "FD": d1 / "crosssectional_roi_means_FD.csv", "MD": d2 / "crosssectional_roi_means_MD.csv",
         "FWMD": d2 / "crosssectional_roi_means_FWMD.csv"}
missing = [str(f) for f in files.values() if not f.is_file()]
assert not missing, "missing per-metric input files:\n" + "\n".join(missing)
parts = []
for m, f in files.items():
    x = pd.read_csv(f)
    assert set(x["metric"].unique()) == {m}, f"{f} contains metrics {x['metric'].unique()}"
    print(f"[input] {m:5s} {f}  rows={len(x)}")
    parts.append(x)
df = pd.concat(parts, ignore_index=True)
df["subject_id"] = df["subject_id"].astype(str)

# ---------------- input checks ----------------
assert sorted(df["metric"].unique()) == sorted(METRICS), f"metrics: {sorted(df['metric'].unique())}"
assert sorted(df["timepoint"].unique()) == sorted(TPS), f"time points: {sorted(df['timepoint'].unique())}"
dup = df.duplicated(["subject_id", "timepoint", "metric", "roi"], keep=False)
assert not dup.any(), f"duplicate records:\n{df.loc[dup, ['subject_id','timepoint','metric','roi']].head(10)}"
nroi = df.groupby(["metric", "timepoint"])["roi"].nunique()
assert (nroi == N_ROI).all(), f"ROI counts not all {N_ROI}:\n{nroi[nroi != N_ROI]}"

covrows = df.dropna(subset=["groups"] + COVS)
conflict = covrows.groupby(["subject_id", "timepoint"])[["groups"] + COVS].nunique()
bad = conflict[(conflict > 1).any(axis=1)]
assert bad.empty, f"conflicting covariates for {len(bad)} participant x time points:\n{bad.head(10)}"
cov = covrows.groupby(["subject_id", "timepoint"])[["groups"] + COVS].first().reset_index()
df = df.drop(columns=[c for c in ["groups"] + COVS if c in df.columns]).merge(cov, on=["subject_id", "timepoint"], how="left")
n_nocov = int(df["groups"].isna().sum())
df = df.dropna(subset=["groups", "value"] + COVS)

print("Group codes per time point (confirm control code matches the expected control n):")
print(cov.groupby(["timepoint", "groups"]).size().unstack().to_string(), "\n")
assert (cov["groups"] == args.control_code).any(), "control code not found in 'groups'"
assert cov["groups"].nunique() == 2, f"expected two group codes, found {cov['groups'].unique()}"

# ---------------- model helpers ----------------
def design(g, C):
    X = np.column_stack([np.ones(len(g)), g, C])
    keep = [0, 1] + [k for k in range(2, X.shape[1]) if np.ptp(X[:, k]) > 0]   # drop constant covariates
    return X[:, keep]

def fit(X, Y):
    """OLS for one or many outcome columns; returns d_adj, t, dof. NaN if group not estimable."""
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return np.full(Y.shape[1], np.nan), np.full(Y.shape[1], np.nan), np.nan
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ Y
    resid = Y - X @ beta
    dof = X.shape[0] - X.shape[1]
    s = np.sqrt((resid ** 2).sum(0) / dof)
    return beta[1] / s, beta[1] / (s * np.sqrt(XtX_inv[1, 1])), dof

rng = np.random.default_rng(args.seed)
rows, ns = [], []
for metric in METRICS:
    for tp in TPS:
        sub = df[(df.metric == metric) & (df.timepoint == tp)]
        Y = sub.pivot(index="subject_id", columns="roi", values="value")
        c = cov[cov.timepoint == tp].set_index("subject_id").reindex(Y.index)
        ok = c["groups"].notna().to_numpy()
        Y, c = Y[ok], c[ok]
        is_ctl = (c["groups"] == args.control_code).to_numpy()
        assert is_ctl.sum() > 0 and (~is_ctl).sum() > 0
        g, C, Ym = is_ctl.astype(float), c[COVS].to_numpy(float), Y.to_numpy(float)
        complete_cols = ~np.isnan(Ym).any(0)
        n_incomplete_rois = int((~complete_cols).sum())

        def all_rois(idx):
            """d_adj, t, dof per ROI for participant index vector idx."""
            d, t, dof = np.full(Ym.shape[1], np.nan), np.full(Ym.shape[1], np.nan), np.full(Ym.shape[1], np.nan)
            if complete_cols.any():
                X = design(g[idx], C[idx])
                d[complete_cols], t[complete_cols], dof[complete_cols] = fit(X, Ym[np.ix_(idx, complete_cols)])
            for j in np.where(~complete_cols)[0]:
                m = ~np.isnan(Ym[idx, j]); ii = idx[m]
                X = design(g[ii], C[ii])
                dj, tj, dfj = fit(X, Ym[ii, j:j + 1]); d[j], t[j], dof[j] = dj[0], tj[0], dfj
            return d, t, dof

        idx_all = np.arange(len(g))
        d_hat, t_hat, dof = all_rois(idx_all)
        p = 2 * stats.t.sf(np.abs(t_hat), dof)
        assert np.isfinite(p).all(), f"non-estimable point estimates for {metric} {tp}"
        q = multipletests(p, method="fdr_bh")[1]

        ic, it = np.where(is_ctl)[0], np.where(~is_ctl)[0]
        boot = np.empty((args.n_boot, Ym.shape[1]))
        for b in range(args.n_boot):
            ib = np.concatenate([rng.choice(ic, len(ic)), rng.choice(it, len(it))])
            boot[b] = all_rois(ib)[0]
        frac_bad = (~np.isfinite(boot)).mean(0)
        assert frac_bad.max() <= 0.01, f"{metric} {tp}: >1% non-finite bootstrap estimates (max {frac_bad.max():.3f})"
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)

        ns.append(dict(metric=metric, timepoint=tp, n_control=int(is_ctl.sum()), n_mTBI=int((~is_ctl).sum()),
                       rois_with_missing=n_incomplete_rois, max_nonfinite_boot=float(frac_bad.max())))
        for j, roi in enumerate(Y.columns):
            rows.append(dict(metric=metric, timepoint=tp, roi=roi,
                             n_control=int((~np.isnan(Ym[:, j]) & is_ctl).sum()),
                             n_mTBI=int((~np.isnan(Ym[:, j]) & ~is_ctl).sum()),
                             d_adj=d_hat[j], ci_lower=lo[j], ci_upper=hi[j], p=p[j], q_BH=q[j],
                             ci_excludes_0=bool(lo[j] > 0 or hi[j] < 0), boot_sd=np.nanstd(boot[:, j], ddof=1)))
        print(f"{metric:5s} {tp:13s} n={int(is_ctl.sum())}/{int((~is_ctl).sum())} (ctl/mTBI)  "
              f"ROIs with missing={n_incomplete_rois}  min q={q.min():.3f}  CIs excluding 0: {int(((lo > 0) | (hi < 0)).sum())}")

res = pd.DataFrame(rows)
assert len(res) == len(METRICS) * len(TPS) * N_ROI == 645, f"expected 645 rows, got {len(res)}"
assert res[["d_adj", "ci_lower", "ci_upper", "p", "q_BH"]].notna().all().all()
res.to_csv(out / "roi_adjusted_d_bootstrap.csv", index=False)
pd.DataFrame(ns).to_csv(out / "sample_sizes.csv", index=False)

print(f"\nRows without covariates dropped: {n_nocov}")
print("\nSample sizes:\n", pd.DataFrame(ns).to_string(index=False))
print("\nq < 0.05:\n", res[res.q_BH < 0.05].round(4).to_string(index=False) if (res.q_BH < 0.05).any() else "none")
print("\nLargest |d_adj| per metric x time point:")
print(res.loc[res.groupby(["metric", "timepoint"])["d_adj"].apply(lambda s: s.abs().idxmax())]
         .round(3).to_string(index=False))

if args.compare_csv:
    u = pd.read_csv(args.compare_csv)
    tpmap = {"tp00": "00-admission", "tp03": "03-months", "tp12": "12-months"}
    u = u.assign(timepoint=u["timepoint"].map(tpmap).fillna(u["timepoint"]))
    m = res.merge(u[["metric", "tract", "timepoint", "d"]], left_on=["metric", "roi", "timepoint"],
                  right_on=["metric", "tract", "timepoint"], how="inner")
    print(f"\nSanity check vs unadjusted whole-ROI d: matched {len(m)} rows (ROI names must match)")
    if len(m):
        print(m.groupby("metric").apply(lambda x: pd.Series({
            "r": np.corrcoef(x.d_adj, x.d)[0, 1], "median_abs_diff": (x.d_adj - x.d).abs().median(),
            "sign_agree": (np.sign(x.d_adj) == np.sign(x.d)).mean()})).round(3).to_string())
print(f"\n[saved] {out/'roi_adjusted_d_bootstrap.csv'}")
