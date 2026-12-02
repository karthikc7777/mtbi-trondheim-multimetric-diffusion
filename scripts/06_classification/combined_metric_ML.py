#!/usr/bin/env python3
"""
comment5_combined_metric_ML.py
==============================
Comment 5, part 2: does combining metric composites improve cross-validated
discrimination of 3-month GOSE beyond the primary metric (FD)?

Reuses the primary pipeline (gose3_within_fold_ML_all_metrics_72h_3m.py, which
must sit in the same folder): identical design matrices, outer splits (5 seeds x
5 folds), within-fold weight/direction derivation (72 h + 3 m effects), inner C
tuning, imputation and scaling. Participants must have all three composites.

Feature sets:  CLINICAL, FD_ONLY, ALL3 (FA + FW-FA + FD composites),
               CLIN_PLUS_FD, CLIN_PLUS_ALL3
Pre-specified complementarity contrasts (BH-FDR across 2 contrasts x 2 time points):
    ALL3 vs FD_ONLY            (does adding FA/FW-FA help an imaging-only model?)
    CLIN_PLUS_ALL3 vs CLIN_PLUS_FD
Descriptive contrasts: ALL3 vs CLINICAL, CLIN_PLUS_ALL3 vs CLINICAL.
Inference: Nadeau-Bengio corrected resampled t-test (as for Table S10).
Check: FD_ONLY / CLIN_PLUS_FD / CLINICAL fold AUCs should reproduce the primary
analysis when the participant set is unchanged (printed, not enforced).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gose3_within_fold_ML_all_metrics_72h_3m as base  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--roi-z-csv", type=Path, required=True)
ap.add_argument("--dm-72h", type=Path, required=True)
ap.add_argument("--dm-3m", type=Path, required=True)
ap.add_argument("--outdir", type=Path, required=True)
ap.add_argument("--primary-fold-aucs", type=Path, default=None,
                help="gose3_ml_rederived_72h_3m_fold_aucs.csv, for the reproduction check")
ap.add_argument("--min-group-n-for-d", type=int, default=3)
ap.add_argument("--n-jobs", type=int, default=1)
args = ap.parse_args()
args.outdir.mkdir(parents=True, exist_ok=True)

METRICS = ["FD", "FA", "FWFA"]
FEATS = {
    "CLINICAL": base.CLINICAL_COLUMNS,
    "FD_ONLY": ["comp_FD"],
    "ALL3": ["comp_FA", "comp_FWFA", "comp_FD"],
    "CLIN_PLUS_FD": base.CLINICAL_COLUMNS + ["comp_FD"],
    "CLIN_PLUS_ALL3": base.CLINICAL_COLUMNS + ["comp_FA", "comp_FWFA", "comp_FD"],
}
CONTRASTS = [("FD_ONLY", "ALL3", "complementarity"), ("CLIN_PLUS_FD", "CLIN_PLUS_ALL3", "complementarity"),
             ("CLINICAL", "ALL3", "descriptive"), ("CLINICAL", "CLIN_PLUS_ALL3", "descriptive")]

design_map = {"00-admission": base.load_full_design_matrix(args.dm_72h, "72 h"),
              "03-months": base.load_full_design_matrix(args.dm_3m, "3 m")}
base.validate_cross_matrix_groups_and_outcomes(design_map)
roi_data = base.attach_group_labels(base.load_roi_z(args.roi_z_csv), design_map)

fold_rows, comp_corr = [], []
for tp in base.TP_ORDER:
    per = {m: base.prepare_metric_dataset(design_map[tp], roi_data, tp, m) for m in METRICS}
    common = sorted(set.intersection(*[set(per[m][0]["subject_id"]) for m in METRICS]))
    data = per["FD"][0].set_index("subject_id").loc[common].reset_index()
    roi_w = {m: per[m][1].reindex(common) for m in METRICS}
    n_fd = len(per["FD"][0])
    print(f"[info] {base.TP_LABEL[tp]}: n with all three metrics = {len(data)} (FD-only analysis n = {n_fd})")
    y = data["GOSE_bin"].to_numpy(int)
    for seed in base.SEED_LIST:
        for fold, (tr, te) in enumerate(StratifiedKFold(base.OUTER_FOLDS, shuffle=True, random_state=seed).split(data, y), 1):
            train, test = data.iloc[tr].copy(), data.iloc[te].copy()
            for m in METRICS:
                w = base.derive_fold_weights(roi_data, m, tp, train["subject_id"], roi_w[m].columns.tolist(), args.min_group_n_for_d)
                ctr, cte = base.make_fold_composites(roi_w[m], tr, te, w)
                train[f"comp_{m}"], test[f"comp_{m}"] = ctr, cte
            r = train[["comp_FA", "comp_FWFA", "comp_FD"]].corr(method="spearman")
            comp_corr.append(dict(timepoint=base.TP_LABEL[tp], seed=seed, outer_fold=fold,
                                  FA_FWFA=r.loc["comp_FA", "comp_FWFA"], FA_FD=r.loc["comp_FA", "comp_FD"],
                                  FWFA_FD=r.loc["comp_FWFA", "comp_FD"]))
            inner = min(base.INNER_FOLDS, int(np.bincount(y[tr], minlength=2).min()))
            for fs, cols in FEATS.items():
                est = base.make_nested_estimator(seed=seed * 100 + fold, inner_splits=inner, n_jobs=args.n_jobs)
                est.fit(train[cols], y[tr])
                auc = roc_auc_score(y[te], est.predict_proba(test[cols])[:, 1])
                fold_rows.append(dict(timepoint_code=tp, timepoint=base.TP_LABEL[tp], seed=seed, outer_fold=fold,
                                      feature_set=fs, n_train=len(tr), n_test=len(te), test_auc=auc))

folds = pd.DataFrame(fold_rows)
folds.to_csv(args.outdir / "comment5_combined_fold_aucs.csv", index=False)
cc = pd.DataFrame(comp_corr)
print("\n[info] Median within-training-fold Spearman correlations between composites:")
print(cc.groupby("timepoint")[["FA_FWFA", "FA_FD", "FWFA_FD"]].median().round(3).to_string())

rows = []
for tp, g in folds.groupby("timepoint_code"):
    w = g.pivot_table(index=["seed", "outer_fold"], columns="feature_set", values="test_auc")
    ratio = (g.groupby(["seed", "outer_fold"]).n_test.first() / g.groupby(["seed", "outer_fold"]).n_train.first()).mean()
    for ref, alt, role in CONTRASTS:
        d = (w[alt] - w[ref]).to_numpy(float)
        J = len(d); m = d.mean(); se = np.sqrt(d.var(ddof=1) * (1 / J + ratio))
        t = m / se; tc = stats.t.ppf(0.975, J - 1)
        rows.append(dict(timepoint=base.TP_LABEL[tp], contrast=f"{alt} vs {ref}", role=role,
                         mean_auc_ref=w[ref].mean(), mean_auc_alt=w[alt].mean(), mean_delta_auc=m,
                         ci_low_corrected=m - tc * se, ci_high_corrected=m + tc * se,
                         p_corrected=2 * stats.t.sf(abs(t), J - 1), n_positive_folds=int((d > 0).sum())))
res = pd.DataFrame(rows)
res["q_complementarity"] = np.nan
cm = res.role.eq("complementarity")
res.loc[cm, "q_complementarity"] = multipletests(res.loc[cm, "p_corrected"], method="fdr_bh")[1]
res.to_csv(args.outdir / "comment5_combined_results.csv", index=False)
pd.set_option("display.width", 220)
print("\n=== Combined-metric contrasts (corrected resampled t-test) ===")
print(res.round(4).to_string(index=False))

if args.primary_fold_aucs and args.primary_fold_aucs.exists():
    p = pd.read_csv(args.primary_fold_aucs)
    p = p[p.metric.eq("FD")].replace({"feature_set": {"METRIC_ONLY": "FD_ONLY", "CLIN_PLUS_METRIC": "CLIN_PLUS_FD"}})
    m = folds.merge(p[["timepoint_code", "seed", "outer_fold", "feature_set", "test_auc"]],
                    on=["timepoint_code", "seed", "outer_fold", "feature_set"], suffixes=("", "_primary"))
    print(f"\n[check] reproduction of primary FD/clinical fold AUCs: {len(m)} matched fold rows, "
          f"max |diff| = {(m.test_auc - m.test_auc_primary).abs().max():.2e}")
print(f"\n[saved] {args.outdir}")
