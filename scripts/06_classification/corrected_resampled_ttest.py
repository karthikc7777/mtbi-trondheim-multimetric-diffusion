#!/usr/bin/env python3
"""
comment3_corrected_resampled_ttest.py
=====================================
Nadeau-Bengio corrected resampled t-test (Nadeau & Bengio, 2003, Mach Learn
52:239-281; Bouckaert & Frank, 2004) for paired fold-level ΔAUCs from repeated
k-fold cross-validation (here 5 seeds x 5 outer folds = 25 paired folds).

  ΔAUC_j  = AUC(alternative)_j - AUC(reference)_j,  j = 1..J (J = 25)
  naive   : var = s^2 / J                        (current analysis)
  corrected: var = s^2 * (1/J + n_test/n_train)  (accounts for overlapping training sets)
  t = mean / sqrt(var),  df = J - 1;  95% CI = mean ± t(0.975, J-1) * sqrt(var)

The script first reproduces the current naive t-tests from the saved results
file (stops if they do not match), then reports corrected p, CI and BH-FDR
(q4: four primary FD contrasts; q12: all 12 metric contrasts), with FDR
applied to 72-hour and 3-month imaging contrasts (prospective or concurrent);
12-month imaging (concurrent 12-month GOSE analysis) is reported descriptively.

Run:
  python comment3_corrected_resampled_ttest.py --folds <..._fold_aucs.csv> --results <..._results.csv> --out <out.csv>
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ap = argparse.ArgumentParser()
ap.add_argument("--folds", required=True)
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--skip-fdr", action="store_true", help="no q values (e.g. LOC sensitivity, reported uncorrected)")
ap.add_argument("--fdr-timepoints", nargs="+", default=["00-admission", "03-months"])
ap.add_argument("--pairs", nargs="+", default=["METRIC_ONLY:CLINICAL", "CLIN_PLUS_METRIC:CLINICAL"],
                help="alternative:reference feature_set codes")
args = ap.parse_args()

f = pd.read_csv(args.folds)
res = pd.read_csv(args.results)
print("feature sets in fold file:", sorted(f.feature_set.unique()))
print("time points:", sorted(f.timepoint.unique()), " notes:", sorted(f.note.unique()))
keys = ["timepoint_code", "timepoint", "note", "metric"]
fold_id = ["seed", "outer_fold"]
dup = f.duplicated(keys + fold_id + ["feature_set"], keep=False)
assert not dup.any(), f"duplicate fold-feature records:\n{f.loc[dup, keys + fold_id + ['feature_set']].head()}"
nsz = f.groupby(keys + fold_id)[["n_train", "n_test"]].nunique()
assert (nsz == 1).all().all(), "n_train/n_test differ between feature sets within a fold"

missing = [pr for pr in args.pairs if any(x not in set(f.feature_set) for x in pr.split(":"))]
if missing:
    raise SystemExit(f"feature sets for {missing} not found; use --pairs ALT:REF with the names listed above")
rows = []
for kv, g in f.groupby(keys):
    w = g.pivot_table(index=fold_id, columns="feature_set", values="test_auc", aggfunc="first")
    sizes = g.groupby(fold_id)[["n_train", "n_test"]].first()
    for pr in args.pairs:
        alt, ref = pr.split(":")
        if alt not in w or ref not in w:
            continue
        d = (w[alt] - w[ref]).dropna()
        J = len(d); m = d.mean(); s2 = d.var(ddof=1)
        assert J == 25, f"{kv} {pr}: {J} paired folds (expected 25)"
        assert s2 > 0 and np.isfinite(s2), f"{kv} {pr}: zero or non-finite fold variance"
        ratio = (sizes.loc[d.index, "n_test"] / sizes.loc[d.index, "n_train"]).mean()
        se_naive = np.sqrt(s2 / J)
        se_corr = np.sqrt(s2 * (1 / J + ratio))
        tcrit = stats.t.ppf(0.975, J - 1)
        t_n, t_c = m / se_naive, m / se_corr
        rows.append(dict(zip(keys, kv), alternative=alt, reference=ref, n_folds=J, n_test_over_n_train=ratio,
                         mean_delta_auc=m, sd_delta_auc=np.sqrt(s2),
                         t_naive=t_n, p_naive=2 * stats.t.sf(abs(t_n), J - 1),
                         t_corrected=t_c, p_corrected=2 * stats.t.sf(abs(t_c), J - 1),
                         ci_low_corrected=m - tcrit * se_corr, ci_high_corrected=m + tcrit * se_corr,
                         n_positive_folds=int((d > 0).sum())))
out = pd.DataFrame(rows)

# ---- reproduce current analysis -------------------------------------------
chk = out.merge(res, left_on=["timepoint_code", "metric", "alternative", "reference"],
                right_on=["timepoint_code", "metric", "alternative_feature_set", "reference_feature_set"], how="inner")
assert len(chk) == len(out), f"matched {len(chk)} of {len(out)} computed contrasts to the results file"
if len(res) != len(out):
    print(f"[note] results file has {len(res)} contrasts; {len(out)} requested via --pairs were checked")
assert not chk.duplicated(["timepoint_code", "metric", "alternative"]).any(), "non-unique match to results file"
pcol = next((c for c in ["p_paired_t", "p_paired_t_uncorrected", "p_paired_ttest", "p_ttest", "p_value", "p", "pvalue", "p_uncorrected"] if c in chk.columns), None)
if pcol is None or "mean_delta_auc_y" not in chk.columns:
    raise SystemExit(f"cannot find mean ΔAUC / p-value columns in results file. Columns: {list(res.columns)}")
dm = (chk.mean_delta_auc_x - chk.mean_delta_auc_y).abs().max()
dp = (chk.p_naive - chk[pcol]).abs().max()
print(f"[check] results-file p column: {pcol}")
print(f"\nReproduction of current results: max |Δ mean ΔAUC| = {dm:.2e}, max |Δ p| = {dp:.2e}")
assert dm < 1e-9 and dp < 1e-6, "naive t-test does not reproduce the saved results - stop and check"

# ---- FDR on corrected p (prospective analyses only, as in the manuscript) ----
out["q12_corrected"] = np.nan; out["q4_corrected"] = np.nan
if not args.skip_fdr:
    pro = out.timepoint_code.isin(args.fdr_timepoints)
    out.loc[pro, "q12_corrected"] = multipletests(out.loc[pro, "p_corrected"], method="fdr_bh")[1]
    fd = pro & out.metric.eq("FD")
    out.loc[fd, "q4_corrected"] = multipletests(out.loc[fd, "p_corrected"], method="fdr_bh")[1]
    assert pro.sum() == 12 and fd.sum() == 4, f"family sizes {pro.sum()} / {fd.sum()} (expected 12 / 4)"

keep = [c for c in ["timepoint_code", "metric", "alternative_feature_set", "reference_feature_set", "contrast", "bootstrap_ci_low",
                     "bootstrap_ci_high", "q_bh_primary_4test", "q_bh_allmetrics_12test"] if c in res.columns]
out = out.merge(res[keep],
                left_on=["timepoint_code", "metric", "alternative", "reference"],
                right_on=["timepoint_code", "metric", "alternative_feature_set", "reference_feature_set"], how="left")
stat_cols = ["mean_delta_auc", "sd_delta_auc", "t_naive", "p_naive", "t_corrected", "p_corrected",
             "ci_low_corrected", "ci_high_corrected", "n_test_over_n_train"]
assert np.isfinite(out[stat_cols].to_numpy(float)).all(), "non-finite statistics"
out.to_csv(args.out, index=False)
cols = ["timepoint", "metric", "contrast", "mean_delta_auc", "bootstrap_ci_low", "bootstrap_ci_high", "p_naive",
        "q_bh_primary_4test", "q_bh_allmetrics_12test", "ci_low_corrected", "ci_high_corrected",
        "p_corrected", "q4_corrected", "q12_corrected", "n_positive_folds", "n_test_over_n_train"]
show = out[[c for c in cols if c in out.columns]]
pd.set_option("display.width", 250)
print("\n", show.round(4).to_string(index=False))
print(f"\n[saved] {args.out}")
