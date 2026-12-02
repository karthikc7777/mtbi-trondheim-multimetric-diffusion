#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_fixed_top15_per_metric_rois_72h_3m_MRupdate.py
============================================

Create ONE canonical fixed top-15 ROI list per metric for the composite and MaD
analyses.

Selection rule
--------------
For each metric separately:
  1. Load MR_update-adjusted cross-sectional case-control effect-summary files
     for 00-admission and 03-months only.
  2. For each ROI, compute mean(abs(effect)) across the two eligible timepoints.
     This is mean(|d|), NOT |mean(d)|.
  3. Rank ROIs within each metric by mean(abs(effect)).
  4. Save the top 15 ROIs per metric.

The output file is then read by both:
  - fixed_top15_per_metric_composite_gose_from_roi_list_MRupdate.py
  - compute_mahal_single_metric_top15_from_roi_list_MRupdate.py

Run:
  python make_fixed_top15_per_metric_rois_72h_3m_MRupdate.py \
    --template-root /path/to/mTBI_Trondheim
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


TP_ORDER = ["00-admission", "03-months"]
TP_LABELS = {
    "00-admission": "72h",
    "03-months": "3m",
}
METRIC_ORDER = ["FA", "FWFA", "FD"]
METRIC_ALIASES = {
    "FA": "FA",
    "FWFA": "FWFA",
    "FW-FA": "FWFA",
    "FA_fwe": "FWFA",
    "FA-FWE": "FWFA",
    "FD": "FD",
}


def norm_metric(x: str) -> str:
    return METRIC_ALIASES.get(str(x), str(x))


def thr_tag(thr: float) -> str:
    return f"{thr:.2f}".replace(".", "p")


def effect_summary_paths(
    template_root: Path,
    tp: str,
    metric: str,
    thr: float,
    suffix: str,
    allow_non_mrupdate_fallback: bool = False,
) -> List[Path]:
    """
    Return candidate paths. By default, only MR_update files are searched.
    """
    jhu = template_root / tp / "template_space" / "fod_template" / "JHU_space"
    tag = thr_tag(thr)

    if metric == "FA":
        mr_paths = [
            jhu / "JHU_voxels_FA_MD" / f"group_effect_summary_voxels_gt{tag}{suffix}.csv",
            jhu / f"group_effect_summary_voxels_gt{tag}{suffix}.csv",
        ]
        fallback = [
            jhu / "JHU_voxels_FA_MD" / f"group_effect_summary_voxels_gt{tag}.csv",
            jhu / f"group_effect_summary_voxels_gt{tag}.csv",
        ]
    elif metric == "FWFA":
        mr_paths = [
            jhu / "JHU_voxels_FWE" / f"group_effect_summary_voxels_fwe_gt{tag}{suffix}.csv",
            jhu / f"group_effect_summary_voxels_fwe_gt{tag}{suffix}.csv",
        ]
        fallback = [
            jhu / "JHU_voxels_FWE" / f"group_effect_summary_voxels_fwe_gt{tag}.csv",
            jhu / f"group_effect_summary_voxels_fwe_gt{tag}.csv",
        ]
    elif metric == "FD":
        mr_paths = [
            jhu / f"group_effect_summary_fixels_gt{tag}_FD_FAreg{suffix}.csv",
            jhu / f"group_effect_summary_fixels_gt{tag}_FD{suffix}.csv",
        ]
        fallback = [
            jhu / f"group_effect_summary_fixels_gt{tag}_FD_FAreg.csv",
            jhu / f"group_effect_summary_fixels_gt{tag}_FD.csv",
        ]
    else:
        raise ValueError(metric)

    return mr_paths + fallback if allow_non_mrupdate_fallback else mr_paths


def find_first_existing(paths: Sequence[Path]) -> Optional[Path]:
    for p in paths:
        if p.is_file():
            return p
    return None


def pick_effect_col(df: pd.DataFrame) -> str:
    """
    Select a signed case-control effect-size column.

    The ROI ranking uses abs(effect), but a signed effect is still required to
    define the mTBI-associated direction. Unsigned columns such as
    mean_abs_d_gt are therefore not accepted.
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
    for column in candidates:
        if column in df.columns:
            values = pd.to_numeric(df[column], errors="coerce")
            if values.notna().any():
                return column

    for column in df.columns:
        lower = column.lower()
        if "abs" in lower:
            continue
        if lower in {"d", "effect"} or "cohen" in lower or "mean_d" in lower:
            values = pd.to_numeric(df[column], errors="coerce")
            if values.notna().any():
                return column

    raise ValueError(
        "Could not find a signed effect-size column. "
        "Expected mean_d_gt, median_d_gt, mean_d, cohens_d, d, or effect. "
        f"Available columns: {list(df.columns)}"
    )


def make_fixed_top15(
    template_root: Path,
    metrics: Sequence[str],
    top_n: int,
    thr: float,
    suffix: str,
    allow_non_mrupdate_fallback: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    warnings = []

    for metric in metrics:
        metric = norm_metric(metric)
        for tp in TP_ORDER:
            paths = effect_summary_paths(
                template_root=template_root,
                tp=tp,
                metric=metric,
                thr=thr,
                suffix=suffix,
                allow_non_mrupdate_fallback=allow_non_mrupdate_fallback,
            )
            path = find_first_existing(paths)

            if path is None:
                warnings.append({
                    "metric": metric,
                    "timepoint": tp,
                    "warning": "effect_summary_not_found",
                    "paths_tried": ";".join(str(p) for p in paths),
                })
                continue

            df = pd.read_csv(path)
            df.columns = [str(c).strip() for c in df.columns]

            if "roi" not in df.columns:
                warnings.append({
                    "metric": metric,
                    "timepoint": tp,
                    "warning": "missing_roi_column",
                    "file": str(path),
                })
                continue

            if "metric" in df.columns:
                df["metric_norm"] = df["metric"].map(norm_metric)
                df = df[df["metric_norm"].eq(metric)].copy()

            if df.empty:
                warnings.append({
                    "metric": metric,
                    "timepoint": tp,
                    "warning": "empty_after_metric_filter",
                    "file": str(path),
                })
                continue

            try:
                effect_col = pick_effect_col(df)
            except Exception as e:
                warnings.append({
                    "metric": metric,
                    "timepoint": tp,
                    "warning": f"effect_col_failed:{e}",
                    "file": str(path),
                })
                continue

            df["effect"] = pd.to_numeric(df[effect_col], errors="coerce")
            df = df.dropna(subset=["roi", "effect"]).copy()

            for _, r in df.iterrows():
                effect = float(r["effect"])
                rows.append({
                    "metric": metric,
                    "timepoint": tp,
                    "timepoint_label": TP_LABELS[tp],
                    "roi": str(r["roi"]),
                    "effect": effect,
                    "abs_effect": abs(effect),
                    "effect_col": effect_col,
                    "ranking_formula": "mean(abs(effect)) across 72 h and 3 m; NOT abs(mean(effect))",
                    "source_file": str(path),
                    "source_file_is_mrupdate": "MRupdate" in str(path),
                })

    condition = pd.DataFrame(rows)

    if condition.empty:
        raise RuntimeError("No effect summary rows found. Check warnings output.")

    rank_rows = []
    for metric, sub in condition.groupby("metric", sort=True):
        rank = (
            sub.groupby("roi", as_index=False)
            .agg(
                mean_effect=("effect", "mean"),
                median_effect=("effect", "median"),
                abs_mean_effect=("effect", lambda x: abs(float(np.nanmean(x)))),
                mean_abs_effect=("abs_effect", "mean"),
                median_abs_effect=("abs_effect", "median"),
                max_abs_effect=("abs_effect", "max"),
                n_timepoints=("timepoint", "nunique"),
                n_conditions=("abs_effect", "size"),
                n_positive=("effect", lambda x: int((np.asarray(x) > 0).sum())),
                n_negative=("effect", lambda x: int((np.asarray(x) < 0).sum())),
                all_sources_mrupdate=("source_file_is_mrupdate", "all"),
                source_files=("source_file", lambda x: ";".join(sorted(set(map(str, x))))),
            )
            .reset_index(drop=True)
        )

        # Require an ROI to have an estimable effect at both eligible timepoints.
        incomplete = rank["n_timepoints"].ne(len(TP_ORDER))
        if incomplete.any():
            for roi in rank.loc[incomplete, "roi"]:
                warnings.append({
                    "metric": metric,
                    "timepoint": "72h_and_3m",
                    "warning": "roi_missing_one_or_more_eligible_timepoints",
                    "roi": roi,
                })
            rank = rank.loc[~incomplete].copy()

        if rank.empty:
            raise RuntimeError(
                f"{metric}: no ROIs had estimable effects at both 72 h and 3 m."
            )

        rank = (
            rank.sort_values(
                ["mean_abs_effect", "roi"],
                ascending=[False, True],
            )
            .reset_index(drop=True)
        )

        rank["metric"] = metric
        rank["metric_rank"] = np.arange(1, len(rank) + 1)
        rank["selected_topN"] = rank["metric_rank"].le(top_n)

        # The effect summaries use positive d for controls > mTBI.
        # Direction-aligned composites therefore multiply Z by the opposite sign.
        rank["case_control_effect_sign"] = np.sign(rank["mean_effect"])
        rank.loc[
            rank["case_control_effect_sign"].eq(0),
            "case_control_effect_sign",
        ] = 1
        rank["mtbi_direction_sign"] = -rank["case_control_effect_sign"]
        rank["selection_sign"] = rank["mtbi_direction_sign"]

        rank["direction_consistency"] = (
            rank[["n_positive", "n_negative"]].max(axis=1)
            / rank["n_conditions"].clip(lower=1)
        )
        rank["ranking_formula"] = "mean(abs(effect)) across 72 h and 3 m; NOT abs(mean(effect))"

        rank_rows.append(rank)

    rankings = pd.concat(rank_rows, ignore_index=True)
    top = rankings[rankings["selected_topN"]].copy()

    warnings_df = pd.DataFrame(warnings)

    if not allow_non_mrupdate_fallback and not condition["source_file_is_mrupdate"].all():
        bad = condition[~condition["source_file_is_mrupdate"]].copy()
        raise RuntimeError(
            "Non-MRupdate source files were used despite allow_non_mrupdate_fallback=False. "
            f"Rows: {len(bad)}"
        )

    return top, rankings, condition, warnings_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-root", default="/path/to/mTBI_Trondheim")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--thr", type=float, default=0.20)
    ap.add_argument("--suffix", default="_MRupdate")
    ap.add_argument("--metrics", nargs="+", default=METRIC_ORDER)
    ap.add_argument(
        "--write-compatibility-copy",
        action="store_true",
        help=(
            "Also write fixed_top15_per_metric_rois_MRupdate.csv for downstream "
            "scripts that expect the legacy filename."
        ),
    )
    ap.add_argument(
        "--allow-non-mrupdate-fallback",
        action="store_true",
        help="Allow fallback to old non-MRupdate effect summaries if MRupdate files are missing.",
    )
    args = ap.parse_args()

    template_root = Path(args.template_root)
    norm_root = template_root / "normative_modelling_baseline_forward_crosssectional_MRupdate"
    outdir = Path(args.outdir) if args.outdir else norm_root
    outdir.mkdir(parents=True, exist_ok=True)

    metrics = [norm_metric(m) for m in args.metrics]

    print("=== Create fixed top-15 ROI list per metric from 72 h and 3 m ===")
    print(f"template_root : {template_root}")
    print(f"outdir        : {outdir}")
    print(f"top_n         : {args.top_n}")
    print(f"metrics       : {metrics}")
    print(f"threshold     : |d| > {args.thr}")
    print("ranking       : mean(abs(effect)) across 72 h and 3 m only")
    print("MRupdate only :", not args.allow_non_mrupdate_fallback)
    print("===============================================")

    top, rankings, condition, warnings = make_fixed_top15(
        template_root=template_root,
        metrics=metrics,
        top_n=args.top_n,
        thr=args.thr,
        suffix=args.suffix,
        allow_non_mrupdate_fallback=args.allow_non_mrupdate_fallback,
    )

    # Explicit 72 h + 3 m filenames.
    top_path = outdir / "fixed_top15_per_metric_rois_72h_3m_MRupdate.csv"
    top_alias_path = outdir / (
        f"fixed_top{args.top_n}_per_metric_rois_by_mean_abs_d_72h_3m_MRupdate.csv"
    )
    ranking_path = outdir / "fixed_top15_per_metric_all_roi_rankings_72h_3m_MRupdate.csv"
    condition_path = outdir / "fixed_top15_per_metric_condition_level_effects_72h_3m_MRupdate.csv"
    warning_path = outdir / "fixed_top15_per_metric_roi_selection_warnings_72h_3m.csv"

    top.to_csv(top_path, index=False)
    top.to_csv(top_alias_path, index=False)
    if args.write_compatibility_copy:
        compatibility_top = outdir / "fixed_top15_per_metric_rois_MRupdate.csv"
        compatibility_ranking = (
            outdir / "fixed_top15_per_metric_all_roi_rankings_MRupdate.csv"
        )
        compatibility_condition = (
            outdir / "fixed_top15_per_metric_condition_level_effects_MRupdate.csv"
        )
        compatibility_warning = (
            outdir / "fixed_top15_per_metric_roi_selection_warnings.csv"
        )

        top.to_csv(compatibility_top, index=False)
        rankings.to_csv(compatibility_ranking, index=False)
        condition.to_csv(compatibility_condition, index=False)
        warnings.to_csv(compatibility_warning, index=False)

        for compatibility_path in [
            compatibility_top,
            compatibility_ranking,
            compatibility_condition,
            compatibility_warning,
        ]:
            print(f"[saved compatibility copy] {compatibility_path}")

    rankings.to_csv(ranking_path, index=False)
    condition.to_csv(condition_path, index=False)
    warnings.to_csv(warning_path, index=False)

    print(f"[saved] {top_path}")
    print(f"[saved] {top_alias_path}")
    print(f"[saved] {ranking_path}")
    print(f"[saved] {condition_path}")
    print(f"[saved] {warning_path}")

    print("\n[selected fixed top-15 ROIs per metric]")
    cols = [
        "metric", "metric_rank", "roi", "mean_effect", "abs_mean_effect",
        "mean_abs_effect", "case_control_effect_sign",
        "mtbi_direction_sign", "selection_sign", "direction_consistency",
        "n_timepoints", "all_sources_mrupdate"
    ]
    print(top.sort_values(["metric", "metric_rank"])[cols].to_string(index=False))

    print("\n✅ Done. Use this 72 h + 3 m ROI file for composite and MaD:")
    print(top_path)


if __name__ == "__main__":
    main()