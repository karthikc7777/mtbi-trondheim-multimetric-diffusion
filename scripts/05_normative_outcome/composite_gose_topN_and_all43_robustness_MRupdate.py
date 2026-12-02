#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
composite_gose_topN_and_all43_robustness_MRupdate.py
====================================================

Robustness/sensitivity composite GOSE analysis for baseline-forward normative Z-scores.

This script is designed to address the reviewer question:
  "Why top 15 ROIs and not top 10, top 20, or all ROIs?"

It runs the same composite GOSE analysis across multiple ROI-set definitions:

  1. top10_per_metric
  2. top15_per_metric
  3. top20_per_metric
  4. allROI_per_metric

ROI ranking/selection
---------------------
ROIs are ranked independently of GOSE outcome, within each metric, using the
mean absolute case-control Cohen's d across the three cross-sectional timepoints.

By default the script tries to read:
  <norm_root>/fixed_top15_per_metric_all_roi_rankings_MRupdate.csv

If this is missing or insufficient for the requested top-N values, it derives
the full ROI rankings directly from the MR_update case-control effect summary
CSVs.

Direction alignment
-------------------
IMPORTANT:
  In the case-control Cohen's d summaries used here:
    positive d = controls > mTBI
    negative d = mTBI > controls

Therefore:
  case_control_effect_sign = sign(mean_effect)
  mtbi_direction_sign      = -sign(mean_effect)

After alignment:
  higher aligned_z = more mTBI-like deviation.

Composite scores
----------------
For each subject × metric × timepoint × ROI-set:

  mean_z:
    mean signed normative_z across ROIs.

  mean_abs_z:
    mean absolute normative_z across ROIs.

  mean_aligned_z:
    mean normative_z after aligning each ROI to the mTBI-associated direction.

  weighted_mean_aligned_z:
    mean aligned_z weighted by ROI mean absolute case-control effect size.

Inference
---------
Within TBI subjects only:
  GOSE 8 vs GOSE <= 7
  Mann-Whitney U test
  Cliff's delta
  AUC for poor outcome
  BH-FDR correction across metric × timepoint tests within each ROI-set × score type.

Run
---
python composite_gose_topN_and_all43_robustness.py \
  --template-root /path/to/mTBI_Trondheim \
  --normative-csv /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/normative_zscores_all_metrics_long.csv

Outputs
-------
<norm_root>/secondary_composite_GOSE_topN_all43_robustness/
  roi_rankings_used_MRupdate.csv
  roi_sets_used_MRupdate.csv
  composite_robustness_subject_scores.csv
  composite_robustness_gose_results.csv
  composite_robustness_gose_FDR_q05.csv
  composite_robustness_best_results_by_set_score.csv
  composite_robustness_pivot_weighted_aligned.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


TP_ORDER = ["00-admission", "03-months", "12-months"]
TP_LABELS = {
    "00-admission": "72h",
    "03-months": "3m",
    "12-months": "12m",
}

TP_INFO = {
    "00-admission": {
        "label": "72h",
        "design_tags": ["00admission", "00-admission", "00_admission"],
    },
    "03-months": {
        "label": "3m",
        "design_tags": ["03months", "03-months", "03_months"],
    },
    "12-months": {
        "label": "12m",
        "design_tags": ["12months", "12-months", "12_months"],
    },
}

METRIC_ORDER = ["FA", "FWFA", "FD"]
METRIC_ALIASES = {
    "FA": "FA",
    "FWFA": "FWFA",
    "FW-FA": "FWFA",
    "FA_fwe": "FWFA",
    "FA-FWE": "FWFA",
    "FAFWE": "FWFA",
    "FD": "FD",
}


def norm_metric(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    return METRIC_ALIASES.get(s, s)


def norm_subject_id(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = re.sub(r"^sub[-_]?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.(mif|nii|nii\.gz|csv)$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"_(FA|FA_fwe|fwe|FWFA|FAFWE|FD|fd)$", "", s, flags=re.IGNORECASE)
    if s.endswith(".0"):
        s = s[:-2]
    return s


def group_label_from_groups(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().lower()
    if s in {"1", "1.0", "control", "controls", "hc", "healthy control", "healthy controls"}:
        return "Control"
    if s in {"-1", "-1.0", "tbi", "mtbi", "mtbi/tbi", "patient", "patients"}:
        return "TBI"
    return str(x)


def gose_label_from_bin(x) -> object:
    try:
        val = float(x)
    except Exception:
        return np.nan
    if not np.isfinite(val):
        return np.nan
    if val == 1 or val == 8:
        return "GOSE 8"
    if val == 0 or val <= 7:
        return "GOSE ≤7"
    return np.nan


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    qvals = np.full_like(pvals, np.nan, dtype=float)

    valid = np.isfinite(pvals)
    p = pvals[valid]
    if len(p) == 0:
        return qvals

    order = np.argsort(p)
    ranked = p[order]
    n = len(ranked)

    ranked_q = ranked * n / np.arange(1, n + 1)
    ranked_q = np.minimum.accumulate(ranked_q[::-1])[::-1]
    ranked_q = np.clip(ranked_q, 0, 1)

    q = np.empty_like(ranked_q)
    q[order] = ranked_q
    qvals[valid] = q
    return qvals


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cliff's delta = P(x > y) - P(x < y).
    x = GOSE 8, y = GOSE <= 7.
    Positive means GOSE 8 has higher score.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) == 0 or len(y) == 0:
        return np.nan

    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float((2.0 * u / (len(x) * len(y))) - 1.0)


def auc_from_mannwhitney(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """
    AUC summaries using score values.

    x = GOSE 8
    y = GOSE <=7 / poor outcome

    auc_poor_outcome:
      AUC > 0.5 means higher score predicts GOSE <=7.
      AUC < 0.5 means higher score predicts GOSE 8.

    auc_best_direction:
      direction-agnostic separation, max(AUC, 1-AUC).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) == 0 or len(y) == 0:
        return {"auc_poor_outcome": np.nan, "auc_best_direction": np.nan}

    try:
        u_x = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
        auc_gose8 = float(u_x / (len(x) * len(y)))
        auc_poor = 1.0 - auc_gose8
        return {
            "auc_poor_outcome": auc_poor,
            "auc_best_direction": max(auc_poor, 1.0 - auc_poor),
        }
    except Exception:
        return {"auc_poor_outcome": np.nan, "auc_best_direction": np.nan}


def thr_tag(thr: float) -> str:
    return f"{thr:.2f}".replace(".", "p")


def effect_summary_paths(template_root: Path, tp: str, metric: str, thr: float, suffix: str) -> List[Path]:
    jhu = template_root / tp / "template_space" / "fod_template" / "JHU_space"
    tag = thr_tag(thr)

    if metric == "FA":
        return [
            jhu / "JHU_voxels_FA_MD" / f"group_effect_summary_voxels_gt{tag}{suffix}.csv",
            jhu / f"group_effect_summary_voxels_gt{tag}{suffix}.csv",
            jhu / "JHU_voxels_FA_MD" / f"group_effect_summary_voxels_gt{tag}.csv",
            jhu / f"group_effect_summary_voxels_gt{tag}.csv",
        ]

    if metric == "FWFA":
        return [
            jhu / "JHU_voxels_FWE" / f"group_effect_summary_voxels_fwe_gt{tag}{suffix}.csv",
            jhu / f"group_effect_summary_voxels_fwe_gt{tag}{suffix}.csv",
            jhu / "JHU_voxels_FWE" / f"group_effect_summary_voxels_fwe_gt{tag}.csv",
            jhu / f"group_effect_summary_voxels_fwe_gt{tag}.csv",
        ]

    if metric == "FD":
        return [
            jhu / f"group_effect_summary_fixels_gt{tag}_FD_FAreg{suffix}.csv",
            jhu / f"group_effect_summary_fixels_gt{tag}_FD{suffix}.csv",
            jhu / f"group_effect_summary_fixels_gt{tag}_FD_FAreg.csv",
            jhu / f"group_effect_summary_fixels_gt{tag}_FD.csv",
        ]

    raise ValueError(metric)


def find_first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for p in paths:
        if p.is_file():
            return p
    return None


def pick_signed_effect_col(df: pd.DataFrame) -> str:
    """
    Pick a SIGNED case-control effect column.

    Do not use mean_abs_d_gt for direction, because sign is required for mTBI alignment.
    """
    candidates = [
        "mean_d_gt",
        "median_d_gt",
        "mean_d",
        "median_d",
        "cohens_d",
        "cohen_d",
        "d",
        "effect",
    ]

    for c in candidates:
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce")
            if vals.notna().sum() > 0:
                return c

    raise ValueError(
        "Could not find a signed effect-size column. "
        "Expected one of mean_d_gt, median_d_gt, mean_d, cohens_d, d. "
        f"Available: {list(df.columns)}"
    )


def derive_roi_rankings_from_effect_summaries(
    template_root: Path,
    metrics: List[str],
    thr: float,
    suffix: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Derive full ROI rankings from per-timepoint case-control effect summaries.
    """
    rows = []
    warnings = []

    for metric in metrics:
        for tp in TP_ORDER:
            paths = effect_summary_paths(template_root, tp, metric, thr, suffix)
            p = find_first_existing(paths)

            if p is None:
                warnings.append({
                    "metric": metric,
                    "timepoint": tp,
                    "warning": "effect_summary_not_found",
                    "paths_tried": ";".join(str(x) for x in paths),
                })
                continue

            df = pd.read_csv(p)
            df.columns = [str(c).strip() for c in df.columns]

            if "roi" not in df.columns:
                warnings.append({
                    "metric": metric,
                    "timepoint": tp,
                    "warning": "missing_roi_column",
                    "file": str(p),
                })
                continue

            if "metric" in df.columns:
                df["metric_norm"] = df["metric"].map(norm_metric)
                df = df[df["metric_norm"].eq(metric)].copy()

            if df.empty:
                warnings.append({
                    "metric": metric,
                    "timepoint": tp,
                    "warning": "empty_or_no_matching_metric_rows",
                    "file": str(p),
                })
                continue

            try:
                effect_col = pick_signed_effect_col(df)
            except Exception as e:
                warnings.append({
                    "metric": metric,
                    "timepoint": tp,
                    "warning": f"signed_effect_col_failed:{e}",
                    "file": str(p),
                })
                continue

            df["effect"] = pd.to_numeric(df[effect_col], errors="coerce")
            df = df.dropna(subset=["roi", "effect"]).copy()

            for _, r in df.iterrows():
                rows.append({
                    "metric": metric,
                    "timepoint": tp,
                    "timepoint_label": TP_LABELS[tp],
                    "roi": str(r["roi"]),
                    "effect": float(r["effect"]),
                    "abs_effect": abs(float(r["effect"])),
                    "effect_col": effect_col,
                    "source_file": str(p),
                })

    cond = pd.DataFrame(rows)
    warn = pd.DataFrame(warnings)

    if cond.empty:
        raise RuntimeError("No effect summary rows found. Check effect-summary paths and warnings.")

    rankings = []
    for metric, sub in cond.groupby("metric", sort=True):
        rank = (
            sub.groupby("roi", as_index=False)
            .agg(
                mean_effect=("effect", "mean"),
                median_effect=("effect", "median"),
                mean_abs_effect=("abs_effect", "mean"),
                median_abs_effect=("abs_effect", "median"),
                max_abs_effect=("abs_effect", "max"),
                n_timepoints=("timepoint", "nunique"),
                n_conditions=("abs_effect", "size"),
                n_positive=("effect", lambda x: int((np.asarray(x) > 0).sum())),
                n_negative=("effect", lambda x: int((np.asarray(x) < 0).sum())),
            )
            .sort_values(["mean_abs_effect", "n_timepoints"], ascending=[False, False])
            .reset_index(drop=True)
        )

        rank["metric"] = metric
        rank["metric_rank"] = np.arange(1, len(rank) + 1)

        # Sign handling:
        # positive d = controls > mTBI, so mTBI direction is negative.
        rank["case_control_effect_sign"] = np.sign(rank["mean_effect"])
        rank.loc[rank["case_control_effect_sign"].eq(0), "case_control_effect_sign"] = 1
        rank["mtbi_direction_sign"] = -rank["case_control_effect_sign"]
        rank["selection_sign"] = rank["mtbi_direction_sign"]  # backward-compatible alias

        rank["direction_consistency"] = (
            rank[["n_positive", "n_negative"]].max(axis=1) / rank["n_conditions"].clip(lower=1)
        )

        rankings.append(rank)

    rankings = pd.concat(rankings, ignore_index=True)
    return rankings, cond, warn


def load_or_derive_roi_rankings(
    template_root: Path,
    rankings_file: Path,
    metrics: List[str],
    max_top_n: int,
    thr: float,
    suffix: str,
    force_derive: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """
    Load full ROI rankings if available and sufficient; otherwise derive them.
    """
    metrics = [norm_metric(m) for m in metrics]

    need_derive = force_derive or (not rankings_file.is_file())
    reason = "force_derive" if force_derive else "ranking_file_missing"

    if not need_derive:
        rank = pd.read_csv(rankings_file)
        rank.columns = [str(c).strip() for c in rank.columns]
        rank["metric"] = rank["metric"].map(norm_metric)

        required = {"metric", "roi", "metric_rank", "mean_effect", "mean_abs_effect"}
        missing = required - set(rank.columns)
        if missing:
            need_derive = True
            reason = f"ranking_file_missing_required_columns:{missing}"
        else:
            rank["metric_rank"] = pd.to_numeric(rank["metric_rank"], errors="coerce")
            rank["mean_effect"] = pd.to_numeric(rank["mean_effect"], errors="coerce")
            rank["mean_abs_effect"] = pd.to_numeric(rank["mean_abs_effect"], errors="coerce")
            rank = rank[rank["metric"].isin(metrics)].copy()

            ok = True
            for metric in metrics:
                max_rank = rank.loc[rank["metric"].eq(metric), "metric_rank"].max()
                if not np.isfinite(max_rank) or max_rank < max_top_n:
                    ok = False
                    reason = f"ranking_file_insufficient_for_{metric}:max_rank={max_rank}:needed={max_top_n}"
                    break

            if ok:
                cond = pd.DataFrame()
                warn = pd.DataFrame()

                if "n_timepoints" not in rank.columns:
                    rank["n_timepoints"] = np.nan
                if "direction_consistency" not in rank.columns:
                    rank["direction_consistency"] = np.nan
                if "n_positive" not in rank.columns:
                    rank["n_positive"] = np.nan
                if "n_negative" not in rank.columns:
                    rank["n_negative"] = np.nan

                # Always recompute direction to guarantee correct interpretation.
                if "selection_sign" in rank.columns:
                    rank["selection_sign_original_from_file"] = pd.to_numeric(rank["selection_sign"], errors="coerce")
                else:
                    rank["selection_sign_original_from_file"] = np.nan

                rank["case_control_effect_sign"] = np.sign(rank["mean_effect"])
                rank.loc[rank["case_control_effect_sign"].eq(0), "case_control_effect_sign"] = 1
                rank["mtbi_direction_sign"] = -rank["case_control_effect_sign"]
                rank["selection_sign"] = rank["mtbi_direction_sign"]

                rank["ranking_source"] = str(rankings_file)
                return rank, cond, warn, "loaded"

    print(f"[info] Deriving ROI rankings from effect summaries because: {reason}")
    rank, cond, warn = derive_roi_rankings_from_effect_summaries(
        template_root=template_root,
        metrics=metrics,
        thr=thr,
        suffix=suffix,
    )
    rank["ranking_source"] = "derived_from_effect_summaries"
    return rank, cond, warn, "derived"


def make_roi_sets(
    rankings: pd.DataFrame,
    metrics: List[str],
    top_ns: List[int],
    include_all43: bool,
) -> pd.DataFrame:
    """
    Create long ROI set definition table.

    Output columns:
      roi_set, roi_set_type, top_n, metric, roi, ...
    """
    rows = []

    for metric in metrics:
        sub = rankings[rankings["metric"].eq(metric)].copy()
        sub = sub.sort_values("metric_rank")

        if sub.empty:
            raise ValueError(f"No ROI rankings available for metric: {metric}")

        for n in top_ns:
            selected = sub[sub["metric_rank"].le(n)].copy()
            if selected["roi"].nunique() != n:
                raise ValueError(
                    f"Requested top {n} for {metric}, but only {selected['roi'].nunique()} available."
                )

            selected["roi_set"] = f"top{n}_per_metric"
            selected["roi_set_type"] = "topN"
            selected["top_n"] = n
            rows.append(selected)

        if include_all43:
            selected = sub.copy()
            selected["roi_set"] = "allROI_per_metric"
            selected["roi_set_type"] = "allROI"
            selected["top_n"] = selected["roi"].nunique()
            rows.append(selected)

    out = pd.concat(rows, ignore_index=True)

    out["alignment_interpretation"] = np.where(
        out["mean_effect"] > 0,
        "controls>mTBI; mTBI-like=lower_z; aligned_sign=-1",
        np.where(
            out["mean_effect"] < 0,
            "mTBI>controls; mTBI-like=higher_z; aligned_sign=+1",
            "mean_effect=0; fallback aligned_sign=+1",
        ),
    )

    keep_cols = [
        "roi_set", "roi_set_type", "top_n",
        "metric", "metric_rank", "roi",
        "mean_effect", "mean_abs_effect",
        "case_control_effect_sign", "mtbi_direction_sign", "selection_sign",
        "direction_consistency", "n_timepoints", "n_positive", "n_negative",
        "alignment_interpretation", "ranking_source",
    ]
    keep_cols = [c for c in keep_cols if c in out.columns]
    return out[keep_cols].copy()


def load_normative(normative_csv: Path) -> pd.DataFrame:
    z = pd.read_csv(normative_csv)
    z.columns = [str(c).strip() for c in z.columns]

    required = {"subject_id", "timepoint", "roi", "metric", "normative_z"}
    missing = required - set(z.columns)
    if missing:
        raise ValueError(f"Normative CSV missing columns {missing}. Available: {list(z.columns)}")

    z["subject_id"] = z["subject_id"].map(norm_subject_id)
    z["metric"] = z["metric"].map(norm_metric)
    z["normative_z"] = pd.to_numeric(z["normative_z"], errors="coerce")

    if "group_label" not in z.columns:
        if "groups" in z.columns:
            z["group_label"] = z["groups"].map(group_label_from_groups)
        elif "group" in z.columns:
            z["group_label"] = z["group"].map(group_label_from_groups)
        else:
            raise ValueError("Normative CSV needs group_label, groups, or group column.")
    else:
        mapped = z["group_label"].map(group_label_from_groups)
        z["group_label"] = mapped.where(mapped.ne(""), z["group_label"])

    if "GOSE_bin" not in z.columns:
        raise ValueError(
            "Normative CSV needs GOSE_bin column. "
            "Rerun the normative script with GOSE merged or add GOSE_bin first."
        )

    z["GOSE_bin"] = pd.to_numeric(z["GOSE_bin"], errors="coerce")
    z["GOSE_label"] = z["GOSE_bin"].map(gose_label_from_bin)

    return z


def build_subject_scores(z: pd.DataFrame, roi_sets: pd.DataFrame) -> pd.DataFrame:
    top_use = roi_sets[[
        "roi_set", "roi_set_type", "top_n",
        "metric", "roi", "metric_rank",
        "mean_effect", "mean_abs_effect",
        "case_control_effect_sign", "mtbi_direction_sign",
        "direction_consistency",
    ]].copy()

    d = z.merge(top_use, on=["metric", "roi"], how="inner")
    d = d.dropna(subset=["normative_z"]).copy()

    d["abs_normative_z"] = d["normative_z"].abs()

    # Direction-aligned score:
    # positive case-control d = controls > mTBI, so mTBI direction = -sign(d).
    d["aligned_normative_z"] = d["normative_z"] * d["mtbi_direction_sign"]

    d["weight"] = pd.to_numeric(d["mean_abs_effect"], errors="coerce").fillna(0)

    score_rows = []

    group_cols = ["roi_set", "roi_set_type", "top_n", "metric", "timepoint", "subject_id"]
    for keys, sub in d.groupby(group_cols, sort=True):
        roi_set, roi_set_type, top_n, metric, tp, sid = keys

        w = sub["weight"].to_numpy(float)
        aligned = sub["aligned_normative_z"].to_numpy(float)

        if np.isfinite(w).sum() == 0 or np.nansum(w) <= 0:
            weighted_aligned = np.nanmean(aligned)
        else:
            weighted_aligned = float(np.nansum(aligned * w) / np.nansum(w))

        score_rows.append({
            "roi_set": roi_set,
            "roi_set_type": roi_set_type,
            "top_n": top_n,
            "metric": metric,
            "timepoint": tp,
            "timepoint_label": TP_LABELS.get(tp, tp),
            "subject_id": sid,
            "group_label": sub["group_label"].iloc[0],
            "GOSE_bin": sub["GOSE_bin"].iloc[0],
            "GOSE_label": sub["GOSE_label"].iloc[0],
            "n_rois_available": sub["roi"].nunique(),
            "expected_n_rois": sub["roi"].nunique() if roi_set_type == "allROI" else int(top_n),
            "mean_z": sub["normative_z"].mean(),
            "mean_abs_z": sub["abs_normative_z"].mean(),
            "mean_aligned_z": sub["aligned_normative_z"].mean(),
            "weighted_mean_aligned_z": weighted_aligned,
            "mean_direction_consistency": sub["direction_consistency"].mean(),
            "mean_abs_effect_weight": sub["mean_abs_effect"].mean(),
        })

    return pd.DataFrame(score_rows)


def test_score(score_df: pd.DataFrame, score_col: str, min_per_group: int) -> Dict:
    d = score_df.copy()
    d = d[d["group_label"].astype(str).str.upper().isin(["TBI", "MTBI", "MTBI/TBI"])].copy()
    d = d.dropna(subset=[score_col, "GOSE_bin"]).copy()
    d = d[d["GOSE_bin"].isin([0, 1])].copy()

    x = d.loc[d["GOSE_bin"].eq(1), score_col].to_numpy(float)  # GOSE 8
    y = d.loc[d["GOSE_bin"].eq(0), score_col].to_numpy(float)  # GOSE <=7

    out = {
        "score_type": score_col,
        "n_total": len(d),
        "n_gose8": len(x),
        "n_gose_le7": len(y),
        "mean_gose8": np.nanmean(x) if len(x) else np.nan,
        "mean_gose_le7": np.nanmean(y) if len(y) else np.nan,
        "median_gose8": np.nanmedian(x) if len(x) else np.nan,
        "median_gose_le7": np.nanmedian(y) if len(y) else np.nan,
        "mean_diff_gose8_minus_le7": (np.nanmean(x) - np.nanmean(y)) if len(x) and len(y) else np.nan,
        "cliffs_delta_gose8_vs_le7": cliffs_delta(x, y),
        "auc_poor_outcome": np.nan,
        "auc_best_direction": np.nan,
        "mw_u": np.nan,
        "mw_p": np.nan,
        "test_status": "not_run",
    }

    if len(x) < min_per_group or len(y) < min_per_group:
        out["test_status"] = f"too_few_per_group:min_per_group={min_per_group}"
        return out

    try:
        mw = stats.mannwhitneyu(x, y, alternative="two-sided")
        out["mw_u"] = float(mw.statistic)
        out["mw_p"] = float(mw.pvalue)
        out.update(auc_from_mannwhitney(x, y))
        out["test_status"] = "ok"
    except Exception as e:
        out["test_status"] = f"failed:{type(e).__name__}:{str(e)[:120]}"

    return out


def run_composite_tests(scores: pd.DataFrame, min_per_group: int) -> pd.DataFrame:
    score_types = ["mean_z", "mean_abs_z", "mean_aligned_z", "weighted_mean_aligned_z"]

    rows = []
    for (roi_set, metric, tp), sub in scores.groupby(["roi_set", "metric", "timepoint"], sort=True):
        for score_col in score_types:
            r = test_score(sub, score_col, min_per_group=min_per_group)
            r.update({
                "roi_set": roi_set,
                "roi_set_type": sub["roi_set_type"].iloc[0],
                "top_n": sub["top_n"].iloc[0],
                "metric": metric,
                "timepoint": tp,
                "timepoint_label": TP_LABELS.get(tp, tp),
                "n_subjects": sub["subject_id"].nunique(),
                "mean_n_rois_available": sub["n_rois_available"].mean(),
                "mean_direction_consistency": sub["mean_direction_consistency"].mean(),
                "mean_abs_effect_weight": sub["mean_abs_effect_weight"].mean(),
            })
            rows.append(r)

    res = pd.DataFrame(rows)

    # FDR across metric × timepoint tests within each ROI-set × score-type family.
    res["mw_q_by_roi_set_score_type"] = np.nan
    for (roi_set, score_type), idx in res.groupby(["roi_set", "score_type"]).groups.items():
        res.loc[idx, "mw_q_by_roi_set_score_type"] = bh_fdr(res.loc[idx, "mw_p"].to_numpy(float))

    # Also provide a more conservative global q across every test in this robustness script.
    res["mw_q_global"] = bh_fdr(res["mw_p"].to_numpy(float))

    res["fdr_q05_by_roi_set_score_type"] = res["mw_q_by_roi_set_score_type"] < 0.05
    res["fdr_q10_by_roi_set_score_type"] = res["mw_q_by_roi_set_score_type"] < 0.10
    res["fdr_q05_global"] = res["mw_q_global"] < 0.05
    res["fdr_q10_global"] = res["mw_q_global"] < 0.10

    res["direction_cliff"] = np.where(
        res["cliffs_delta_gose8_vs_le7"] > 0,
        "GOSE8 higher score",
        np.where(
            res["cliffs_delta_gose8_vs_le7"] < 0,
            "GOSE<=7 higher score",
            "no difference",
        ),
    )

    res["aligned_score_interpretation"] = np.where(
        res["score_type"].isin(["mean_aligned_z", "weighted_mean_aligned_z"]),
        "higher = more mTBI-like deviation",
        "",
    )

    return res.sort_values(["roi_set", "score_type", "mw_p"]).reset_index(drop=True)


def save_best_tables(results: pd.DataFrame, outdir: Path) -> None:
    best = (
        results.sort_values(["roi_set", "score_type", "mw_p"])
        .groupby(["roi_set", "score_type"], as_index=False)
        .first()
    )
    best_path = outdir / "composite_robustness_best_results_by_set_score.csv"
    best.to_csv(best_path, index=False)
    print(f"[saved] {best_path}")

    pivot = (
        results[results["score_type"].eq("weighted_mean_aligned_z")]
        .assign(metric_timepoint=lambda x: x["metric"] + "_" + x["timepoint_label"])
        .pivot_table(
            index="roi_set",
            columns="metric_timepoint",
            values=["cliffs_delta_gose8_vs_le7", "mw_p", "mw_q_by_roi_set_score_type"],
            aggfunc="first",
        )
    )
    pivot_path = outdir / "composite_robustness_pivot_weighted_aligned.csv"
    pivot.to_csv(pivot_path)
    print(f"[saved] {pivot_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-root", default="/path/to/mTBI_Trondheim")
    ap.add_argument("--normative-csv", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--rankings-file", default=None, help="Full all-ROI ranking CSV. Default: <norm_root>/fixed_top15_per_metric_all_roi_rankings_MRupdate.csv")
    ap.add_argument("--top-n-list", nargs="+", type=int, default=[10, 15, 20])
    ap.add_argument("--no-all43", action="store_true", help="Do not include allROI_per_metric.")
    ap.add_argument("--thr", type=float, default=0.20)
    ap.add_argument("--suffix", default="_MRupdate")
    ap.add_argument("--metrics", nargs="+", default=METRIC_ORDER)
    ap.add_argument("--min-per-group", type=int, default=5)
    ap.add_argument("--force-derive-rankings", action="store_true", help="Ignore rankings file and derive from effect summaries.")
    args = ap.parse_args()

    metrics = [norm_metric(m) for m in args.metrics]
    top_ns = sorted(set(args.top_n_list))
    max_top_n = max(top_ns) if top_ns else 0

    template_root = Path(args.template_root)
    norm_root = template_root / "normative_modelling_baseline_forward_crosssectional_MRupdate"

    normative_csv = Path(args.normative_csv) if args.normative_csv else norm_root / "normative_zscores_all_metrics_long.csv"
    rankings_file = Path(args.rankings_file) if args.rankings_file else norm_root / "fixed_top15_per_metric_all_roi_rankings_MRupdate.csv"

    outdir = Path(args.outdir) if args.outdir else norm_root / "secondary_composite_GOSE_topN_all43_robustness"
    outdir.mkdir(parents=True, exist_ok=True)

    print("=== Composite GOSE robustness: top-N and all-ROI ===")
    print(f"template_root : {template_root}")
    print(f"normative_csv : {normative_csv}")
    print(f"rankings_file : {rankings_file}")
    print(f"outdir        : {outdir}")
    print(f"metrics       : {metrics}")
    print(f"top_n_list    : {top_ns}")
    print(f"include_allROI: {not args.no_all43}")
    print(f"threshold     : |d| > {args.thr}")
    print(f"suffix        : {args.suffix}")
    print("====================================================")

    if not normative_csv.is_file():
        raise FileNotFoundError(f"Normative CSV not found: {normative_csv}")

    rankings, cond, warnings, ranking_mode = load_or_derive_roi_rankings(
        template_root=template_root,
        rankings_file=rankings_file,
        metrics=metrics,
        max_top_n=max_top_n,
        thr=args.thr,
        suffix=args.suffix,
        force_derive=args.force_derive_rankings,
    )

    rankings_path = outdir / "roi_rankings_used_MRupdate.csv"
    rankings.to_csv(rankings_path, index=False)
    print(f"[saved] {rankings_path}")
    print(f"[info] ranking_mode: {ranking_mode}")

    if not cond.empty:
        cond_path = outdir / "roi_ranking_condition_level_effects_MRupdate.csv"
        cond.to_csv(cond_path, index=False)
        print(f"[saved] {cond_path}")

    if not warnings.empty:
        warn_path = outdir / "roi_ranking_warnings_MRupdate.csv"
        warnings.to_csv(warn_path, index=False)
        print(f"[saved] {warn_path}")

    roi_sets = make_roi_sets(
        rankings=rankings,
        metrics=metrics,
        top_ns=top_ns,
        include_all43=(not args.no_all43),
    )

    roi_sets_path = outdir / "roi_sets_used_MRupdate.csv"
    roi_sets.to_csv(roi_sets_path, index=False)
    print(f"[saved] {roi_sets_path}")

    print("\n[ROI set counts]")
    print(
        roi_sets.groupby(["roi_set", "metric"])
        .agg(n_rois=("roi", "nunique"))
        .reset_index()
        .to_string(index=False)
    )

    print("\n[Sign audit]")
    print(
        roi_sets.groupby(["roi_set", "metric"])
        .agg(
            n_control_gt_mtbi=("case_control_effect_sign", lambda x: int((pd.Series(x) > 0).sum())),
            n_mtbi_gt_control=("case_control_effect_sign", lambda x: int((pd.Series(x) < 0).sum())),
            mean_direction_consistency=("direction_consistency", "mean"),
        )
        .reset_index()
        .to_string(index=False)
    )

    z = load_normative(normative_csv)
    scores = build_subject_scores(z, roi_sets)

    score_path = outdir / "composite_robustness_subject_scores.csv"
    scores.to_csv(score_path, index=False)
    print(f"[saved] {score_path}")

    print("\n[Subject score summary]")
    print(
        scores.groupby(["roi_set", "metric", "timepoint"])
        .agg(
            n_subjects=("subject_id", "nunique"),
            n_tbi_subject_rows=("group_label", lambda x: int(pd.Series(x).astype(str).str.upper().isin(["TBI", "MTBI", "MTBI/TBI"]).sum())),
            mean_n_rois=("n_rois_available", "mean"),
        )
        .reset_index()
        .to_string(index=False)
    )

    results = run_composite_tests(scores, min_per_group=args.min_per_group)

    res_path = outdir / "composite_robustness_gose_results.csv"
    sig_path = outdir / "composite_robustness_gose_FDR_q05.csv"

    results.to_csv(res_path, index=False)
    results[results["fdr_q05_by_roi_set_score_type"]].to_csv(sig_path, index=False)

    print(f"[saved] {res_path}")
    print(f"[saved] {sig_path}")

    save_best_tables(results, outdir)

    print("\n[Weighted aligned results]")
    print(
        results[results["score_type"].eq("weighted_mean_aligned_z")][[
            "roi_set", "metric", "timepoint_label",
            "n_gose8", "n_gose_le7",
            "cliffs_delta_gose8_vs_le7",
            "auc_poor_outcome", "auc_best_direction",
            "mw_p", "mw_q_by_roi_set_score_type",
            "fdr_q05_by_roi_set_score_type",
            "direction_cliff",
            "aligned_score_interpretation",
        ]]
        .sort_values(["roi_set", "mw_p"])
        .to_string(index=False)
    )

    print("\n[All score-type best results by ROI set]")
    print(
        results.sort_values(["roi_set", "score_type", "mw_p"])
        .groupby(["roi_set", "score_type"])
        .head(1)[[
            "roi_set", "score_type", "metric", "timepoint_label",
            "cliffs_delta_gose8_vs_le7",
            "auc_best_direction",
            "mw_p", "mw_q_by_roi_set_score_type",
            "fdr_q05_by_roi_set_score_type",
            "direction_cliff",
        ]]
        .to_string(index=False)
    )

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
