#!/usr/bin/env python3
"""
comment4_build_72hOnly_composites.py  (v3: uses the original rankings/effect summaries)
====================================================================================
Comment 4 sensitivity: rebuild the full-sample 72-hour direction-aligned
composites with ROI weights and directions taken from 72-hour case-control
effects only.

Original definition (composite_gose_topN_and_all43_robustness_MRupdate.py, run with
fixed_top15_per_metric_all_roi_rankings_72h_3m_MRupdate.csv):
    effect_r,t = suprathreshold element-wise mean signed d (mean_d_gt) in ROI r,
                 from group_effect_summary_*_gt0p20_MRupdate.csv at t = 72 h, 3 m
    weight_r   = mean_t |effect_r,t|          (mean_abs_effect)
    sign_r     = -sign(mean_t effect_r,t)     (mtbi_direction_sign)
    composite  = sum_r w_r * sign_r * Z_r / sum_r w_r   over ROIs with non-missing Z

Step 1 (check): rebuild the original composites from the saved rankings file and
require exact numerical agreement with the saved subject scores (all visits).
Step 2: weights/signs from the 72-hour effect summary only (ROIs without
suprathreshold elements at 72 h get weight 0); rebuild 72-hour composites;
3-m and 12-m rows are copied unchanged. Output roi_set: allROI_per_metric_72hOnly.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--normative-csv", type=Path, required=True)
ap.add_argument("--composite-dir", type=Path, required=True,
                help="folder with roi_rankings_used_MRupdate.csv and composite_robustness_subject_scores.csv")
ap.add_argument("--out-csv", type=Path, required=True)
ap.add_argument("--roi-set", default="allROI_per_metric")
ap.add_argument("--atol", type=float, default=1e-6)
ap.add_argument("--n-roi", type=int, default=43)
args = ap.parse_args()

METRICS = ["FA", "FWFA", "FD"]
ALIAS = {"FW-FA": "FWFA", "FA_fwe": "FWFA", "FA-FWE": "FWFA", "FAFWE": "FWFA"}
nid = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
norm_metric = lambda s: s.astype(str).str.strip().replace(ALIAS)

# ---------------- inputs ----------------
rank = pd.read_csv(args.composite_dir / "roi_rankings_used_MRupdate.csv")
rank["metric"] = norm_metric(rank["metric"])
print("ranking formula:", rank["ranking_formula"].dropna().unique()[:1])
print("ranking source :", rank["ranking_source"].dropna().unique()[:1])

scores = pd.read_csv(args.composite_dir / "composite_robustness_subject_scores.csv")
scores["subject_id"] = nid(scores["subject_id"]); scores["metric"] = norm_metric(scores["metric"])
ref = scores[scores.roi_set.eq(args.roi_set)][["subject_id", "timepoint", "metric", "weighted_mean_aligned_z"]].copy()

z = pd.read_csv(args.normative_csv)
z["subject_id"] = nid(z["subject_id"]); z["metric"] = norm_metric(z["metric"])
z["normative_z"] = pd.to_numeric(z["normative_z"], errors="coerce")
z = z[z.metric.isin(METRICS)].dropna(subset=["normative_z"])
assert not z.duplicated(["subject_id", "timepoint", "metric", "roi"]).any(), "duplicate normative rows"


def composites(weights):
    """weights: metric, roi, w, sign -> subject composites for all visits (original formula)."""
    d = z.merge(weights, on=["metric", "roi"], how="inner")
    d["num"] = d.w * d.sign * d.normative_z
    g = d.groupby(["subject_id", "timepoint", "metric"]).agg(num=("num", "sum"), den=("w", "sum")).reset_index()
    g["weighted_mean_aligned_z"] = g.num / g.den
    return g[["subject_id", "timepoint", "metric", "weighted_mean_aligned_z"]]


# ---------------- Step 1: reproduce original ----------------
w_orig = rank[["metric", "roi", "mean_abs_effect", "mtbi_direction_sign"]].rename(
    columns={"mean_abs_effect": "w", "mtbi_direction_sign": "sign"})
w_orig["w"] = pd.to_numeric(w_orig.w, errors="coerce").fillna(0)
for m in METRICS:
    n = w_orig[w_orig.metric.eq(m)].roi.nunique()
    assert n == args.n_roi, f"{m}: {n} ROIs in rankings (expected {args.n_roi})"

mine = composites(w_orig)
chk = ref.merge(mine, on=["subject_id", "timepoint", "metric"], how="left", suffixes=("_old", "_new"))
print("\nStep 1 - reproduction of saved composites:")
for (m, tp), g in chk.groupby(["metric", "timepoint"]):
    miss = int(g.weighted_mean_aligned_z_new.isna().sum())
    diff = (g.weighted_mean_aligned_z_new - g.weighted_mean_aligned_z_old).abs().max()
    print(f"  {m:5s} {tp:13s} n={len(g):3d} unmatched={miss} max|diff|={diff:.2e}")
    assert miss == 0 and diff <= args.atol, "original composites not reproduced - stop"

# ---------------- Step 2: 72-hour-only weights ----------------
def first_72h_source(srcs):
    for p in str(srcs).split(";"):
        if "/00-admission/" in p:
            return p.strip()
    return None

rows = []
for m in METRICS:
    srcs = rank.loc[rank.metric.eq(m), "source_files"].map(first_72h_source).dropna().unique()
    assert len(srcs) == 1, f"{m}: 72-h source file not unique: {srcs}"
    es = pd.read_csv(srcs[0])
    if "metric" in es.columns:
        es = es[norm_metric(es["metric"]).eq(m)]
    col = next(c for c in ["mean_d_gt", "median_d_gt", "mean_d", "median_d", "cohens_d", "cohen_d", "d", "effect"]
               if c in es.columns and pd.to_numeric(es[c], errors="coerce").notna().any())
    es = es.assign(effect=pd.to_numeric(es[col], errors="coerce")).dropna(subset=["roi", "effect"])
    print(f"\n{m}: 72-h effects from {Path(srcs[0]).name} (column {col}); ROIs with an estimate: {es.roi.nunique()}/{args.n_roi}")
    for roi in rank.loc[rank.metric.eq(m), "roi"]:
        e = es.loc[es.roi.astype(str).eq(str(roi)), "effect"]
        if len(e):
            eff = float(e.iloc[0])
            rows.append(dict(metric=m, roi=roi, w=abs(eff), sign=-np.sign(eff) if eff != 0 else -1.0))
        else:
            rows.append(dict(metric=m, roi=roi, w=0.0, sign=-1.0))   # no suprathreshold elements at 72 h
w72 = pd.DataFrame(rows)

print("\nWeights and directions, 72-h only vs original (72 h + 3 m):")
cmp = w72.merge(w_orig, on=["metric", "roi"], suffixes=("_72", "_orig"))
for m, g in cmp.groupby("metric"):
    used = g.w_72 > 0
    flips = int(((g.sign_72 != g.sign_orig) & used).sum())
    print(f"  {m:5s} ROIs with weight>0: {int(used.sum())}/{len(g)}; weight r={np.corrcoef(g.w_72, g.w_orig)[0,1]:.3f}; "
          f"direction flips (weighted ROIs): {flips}")

new72 = composites(w72)
new72 = new72[new72.timepoint.eq("00-admission")]
base72 = ref[ref.timepoint.eq("00-admission")]
assert len(new72.merge(base72, on=["subject_id", "metric"])) == len(base72), "participants lost at 72 h"
assert np.isfinite(new72.weighted_mean_aligned_z).all(), "non-finite 72-h scores"
for m in METRICS:
    a = base72[base72.metric.eq(m)].merge(new72[new72.metric.eq(m)], on="subject_id")
    print(f"  {m:5s} 72-h composites, 72-h-only vs original: r={np.corrcoef(a.iloc[:, 3], a.iloc[:, -1])[0, 1]:.3f}")

out = pd.concat([ref[~ref.timepoint.eq("00-admission")], new72[new72.subject_id.isin(base72.subject_id)]],
                ignore_index=True)
out["roi_set"] = args.roi_set + "_72hOnly"
assert len(out) == len(ref)
out[["subject_id", "roi_set", "timepoint", "metric", "weighted_mean_aligned_z"]].to_csv(args.out_csv, index=False)
print(f"\n[check] 3-m/12-m rows copied unchanged; [saved] {args.out_csv}  (roi_set={args.roi_set}_72hOnly)")
