#!/usr/bin/env python3
"""
comment5_composite_correlations.py
==================================
Comment 5, part 1: how related are the FA, FW-FA and FD direction-aligned
composites?

For each imaging time point (72 h, 3 m, 12 m), using mTBI participants with all
three composites available:
  * Spearman correlations between metric composites (FA-FWFA, FA-FD, FWFA-FD),
    with participant-level bootstrap 95% CIs (2,000 resamples)
  * shared variance (rho^2)
Descriptive outcome check (3-month GOSE, 72 h and 3 m imaging only):
  * Cliff's delta / AUC for an equally weighted combined composite
    (mean of the three within-time-point z-standardised composites), shown
    beside the single-metric values. This is descriptive; the formal test of
    combination is the cross-validated analysis in part 2.

Inputs: the primary composite scores (allROI_per_metric) and the time-point
design matrices used for Table S7A.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--scores-csv", type=Path, required=True)
ap.add_argument("--dm-72h", type=Path, required=True)
ap.add_argument("--dm-3m", type=Path, required=True)
ap.add_argument("--dm-12m", type=Path, required=True)
ap.add_argument("--roi-set", default="allROI_per_metric")
ap.add_argument("--outdir", type=Path, required=True)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=2028)
args = ap.parse_args()
args.outdir.mkdir(parents=True, exist_ok=True)

TPS = {"00-admission": "72 h", "03-months": "3 m", "12-months": "12 m"}
PAIRS = [("FA", "FWFA"), ("FA", "FD"), ("FWFA", "FD")]
nid = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
rng = np.random.default_rng(args.seed)

sc = pd.read_csv(args.scores_csv)
sc = sc[sc.roi_set.eq(args.roi_set)].copy()
sc["subject_id"] = nid(sc["subject_id"])
sc["metric"] = sc["metric"].replace({"FW-FA": "FWFA"})
wide_all = sc.pivot_table(index=["subject_id", "timepoint"], columns="metric",
                          values="weighted_mean_aligned_z", aggfunc="first").reset_index()

dms = {"00-admission": args.dm_72h, "03-months": args.dm_3m, "12-months": args.dm_12m}
corr_rows, assoc_rows = [], []
for tp, lab in TPS.items():
    dm = pd.read_csv(dms[tp])
    dm["subject_id"] = nid(dm["subject_id"])
    mtbi = dm.loc[pd.to_numeric(dm["groups"], errors="coerce").eq(-1), ["subject_id"] +
                  (["GOSE_bin"] if "GOSE_bin" in dm.columns else [])]
    w = wide_all[wide_all.timepoint.eq(tp)].merge(mtbi, on="subject_id", how="inner").dropna(subset=["FA", "FWFA", "FD"])
    n = len(w)
    X = w[["FA", "FWFA", "FD"]].to_numpy(float)
    for a, b in PAIRS:
        i, j = ["FA", "FWFA", "FD"].index(a), ["FA", "FWFA", "FD"].index(b)
        rho = stats.spearmanr(X[:, i], X[:, j]).statistic
        boots = np.empty(args.n_boot)
        for k in range(args.n_boot):
            idx = rng.integers(0, n, n)
            boots[k] = stats.spearmanr(X[idx, i], X[idx, j]).statistic
        lo, hi = np.percentile(boots, [2.5, 97.5])
        corr_rows.append(dict(timepoint=lab, pair=f"{a}-{b}".replace("FWFA", "FW-FA"), n_mTBI=n,
                              spearman_rho=rho, ci_low=lo, ci_high=hi, shared_variance=rho ** 2))

    # descriptive combined composite vs 3-month GOSE (72 h, 3 m only)
    if tp != "12-months" and "GOSE_bin" in w.columns:
        g = w.dropna(subset=["GOSE_bin"]).copy()
        z = (g[["FA", "FWFA", "FD"]] - g[["FA", "FWFA", "FD"]].mean()) / g[["FA", "FWFA", "FD"]].std(ddof=1)
        g["COMBINED"] = z.mean(axis=1)
        for m in ["FA", "FWFA", "FD", "COMBINED"]:
            poor = g.loc[g.GOSE_bin.eq(0), m].to_numpy(float)
            good = g.loc[g.GOSE_bin.eq(1), m].to_numpy(float)
            u, p = stats.mannwhitneyu(poor, good, alternative="two-sided")
            auc = u / (len(poor) * len(good))
            assoc_rows.append(dict(timepoint=lab, composite=m.replace("FWFA", "FW-FA"), n_poor=len(poor), n_good=len(good),
                                   cliffs_delta=2 * auc - 1, auc=auc, p=p))

corr = pd.DataFrame(corr_rows)
assoc = pd.DataFrame(assoc_rows)
corr.to_csv(args.outdir / "composite_correlations.csv", index=False)
assoc.to_csv(args.outdir / "combined_composite_gose3_descriptive.csv", index=False)
pd.set_option("display.width", 200)
print("=== Spearman correlations between metric composites (mTBI) ===")
print(corr.round(3).to_string(index=False))
print("\n=== Descriptive: single vs equally weighted combined composite, 3-month GOSE ===")
print("(n here = participants with all three composites; may differ slightly from Table S7A)")
print(assoc.round(3).to_string(index=False))
print(f"\n[saved] {args.outdir}")
