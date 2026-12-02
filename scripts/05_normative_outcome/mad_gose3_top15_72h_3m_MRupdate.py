#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mad_gose3_top15_72h_3m_MRupdate.py
==================================

Single-metric Mahalanobis-distance (MaD) analysis of 3-month GOSE using
72-hour and 3-month baseline-forward normative Z-scores only.

Purpose
-------
This direction-agnostic analysis asks whether participants with incomplete
3-month recovery (GOSE <=7) show greater multivariate distance from the
contemporaneous control distribution than participants with GOSE 8.

The canonical top-15 ROI list is derived independently of GOSE using only
72-hour and 3-month case-control effects. By default, this script reads:

    fixed_top15_per_metric_rois_72h_3m_MRupdate.csv

For each metric and imaging time point, Ledoit-Wolf covariance is fitted using
controls only. MaD is then calculated for all participants, and outcome-group
comparisons are performed within the mTBI group.

Outcome coding and direction
----------------------------
GOSE_bin:
    0 = GOSE <=7
    1 = GOSE 8

Cliff's delta is oriented as GOSE <=7 minus GOSE 8. Therefore:
    positive delta = greater MaD in the GOSE <=7 group

AUC treats GOSE <=7 as the positive class. Therefore:
    AUC > 0.5 = higher MaD is associated with GOSE <=7

Multiplicity
------------
BH-FDR is applied across the planned six-test family:
    3 metrics x 2 imaging time points (72 h and 3 m)

Example
-------
python mad_gose3_top15_72h_3m_MRupdate.py \
  --template-root /path/to/mTBI_Trondheim \
  --normative-csv /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/normative_zscores_all_metrics_long.csv \
  --roi-list /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/fixed_top15_per_metric_rois_72h_3m_MRupdate.csv

Outputs
-------
<outdir>/
    mad_gose3_roi_list_used.csv
    mad_gose3_subject_scores.csv
    mad_gose3_control_reference_summary.csv
    mad_gose3_results.csv
    mad_gose3_FDR_q05.csv
    mad_gose3_warnings.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf


TP_ORDER = ["00-admission", "03-months"]
TP_LABELS = {
    "00-admission": "72 h",
    "03-months": "3 m",
}

METRIC_ORDER = ["FA", "FWFA", "FD"]
METRIC_ALIASES = {
    "FA": "FA",
    "FWFA": "FWFA",
    "FW-FA": "FWFA",
    "FW_FA": "FWFA",
    "FA_fwe": "FWFA",
    "FA-FWE": "FWFA",
    "FAFWE": "FWFA",
    "FD": "FD",
}

PLANNED_FAMILY_SIZE = len(TP_ORDER) * len(METRIC_ORDER)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--template-root",
        type=Path,
        default=Path(
            "/path/to/mTBI_Trondheim"
        ),
    )
    parser.add_argument("--normative-csv", type=Path, default=None)
    parser.add_argument("--roi-list", type=Path, default=None)
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument(
        "--gose-column",
        default="GOSE_bin",
        help="Binary 3-month GOSE column: 0=GOSE<=7, 1=GOSE8.",
    )
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--metrics", nargs="+", default=METRIC_ORDER)
    parser.add_argument("--min-controls", type=int, default=10)
    parser.add_argument("--min-features", type=int, default=2)
    parser.add_argument("--min-per-group", type=int, default=5)
    return parser.parse_args()


def norm_metric(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return METRIC_ALIASES.get(text, METRIC_ALIASES.get(text.upper(), text))


def norm_subject_id(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = re.sub(r"^sub[-_]?", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\.(mif|nii|nii\.gz|csv)$", "", text, flags=re.IGNORECASE
    )
    text = re.sub(
        r"_(FA|FA_fwe|fwe|FWFA|FAFWE|FD|fd)$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\.0$", "", text)


def group_label_from_value(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    if text in {
        "1",
        "1.0",
        "control",
        "controls",
        "hc",
        "healthy control",
        "healthy controls",
    }:
        return "Control"
    if text in {
        "-1",
        "-1.0",
        "tbi",
        "mtbi",
        "mtbi/tbi",
        "patient",
        "patients",
    }:
        return "TBI"
    return str(value).strip()


def require_columns(
    dataframe: pd.DataFrame, required: Sequence[str], source: str
) -> None:
    missing = sorted(set(required).difference(dataframe.columns))
    if missing:
        raise KeyError(f"{source} is missing required columns: {missing}")


def apply_bh_planned_family(
    p_values: Sequence[float], family_size: int
) -> np.ndarray:
    """BH adjustment retaining the planned family size if a test is missing."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not valid.any():
        return q

    p_valid = p[valid]
    order = np.argsort(p_valid)
    ranked = (
        p_valid[order]
        * family_size
        / np.arange(1, len(p_valid) + 1, dtype=float)
    )
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)

    adjusted = np.empty_like(ranked)
    adjusted[order] = ranked
    q[valid] = adjusted
    return q


def load_normative(path: Path, gose_column: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    data.columns = [str(column).strip() for column in data.columns]
    require_columns(
        data,
        ["subject_id", "timepoint", "roi", "metric", "normative_z"],
        str(path),
    )
    if gose_column not in data.columns:
        raise KeyError(
            f"{path} does not contain the requested 3-month outcome column "
            f"{gose_column!r}. Available GOSE-like columns: "
            f"{[c for c in data.columns if 'GOSE' in c.upper()]}"
        )

    data = data.copy()
    data["subject_id"] = data["subject_id"].map(norm_subject_id)
    data["metric"] = data["metric"].map(norm_metric)
    data["normative_z"] = pd.to_numeric(
        data["normative_z"], errors="coerce"
    )
    data["GOSE_3m_bin"] = pd.to_numeric(
        data[gose_column], errors="coerce"
    )

    if "group_label" in data.columns:
        data["group_label"] = data["group_label"].map(
            group_label_from_value
        )
    elif "groups" in data.columns:
        data["group_label"] = data["groups"].map(group_label_from_value)
    elif "group" in data.columns:
        data["group_label"] = data["group"].map(group_label_from_value)
    else:
        raise KeyError(
            f"{path} must contain group_label, groups, or group."
        )

    data = data.loc[
        data["timepoint"].isin(TP_ORDER)
        & data["metric"].isin(METRIC_ORDER)
        & data["subject_id"].ne("")
    ].copy()

    observed = data["GOSE_3m_bin"].dropna()
    invalid = sorted(set(observed.unique()) - {0, 1})
    if invalid:
        raise ValueError(
            f"{gose_column} must contain only 0, 1, or missing; found "
            f"{invalid}."
        )

    # Audit consistency with a raw 3-month GOSE field when available.
    raw_candidates = [
        "GOSE_3months",
        "GOSE3months",
        "GOSE_3m",
        "GOSE3m",
    ]
    raw_column = next(
        (column for column in raw_candidates if column in data.columns), None
    )
    if raw_column is not None:
        raw = pd.to_numeric(data[raw_column], errors="coerce")
        check = raw.notna() & data["GOSE_3m_bin"].notna()
        expected = np.where(raw.eq(8), 1.0, 0.0)
        mismatch = check & ~np.isclose(
            data["GOSE_3m_bin"], expected, equal_nan=True
        )
        if mismatch.any():
            examples = data.loc[
                mismatch,
                ["subject_id", raw_column, "GOSE_3m_bin"],
            ].head(10)
            raise ValueError(
                f"{gose_column} is inconsistent with {raw_column}. "
                f"Examples:\n{examples.to_string(index=False)}"
            )

    # Ensure each participant has one group and, when observed, one outcome.
    group_conflicts = data.groupby("subject_id")["group_label"].nunique()
    if (group_conflicts > 1).any():
        raise ValueError(
            "Conflicting group labels found for participants: "
            f"{group_conflicts[group_conflicts > 1].index[:10].tolist()}"
        )
    outcome_conflicts = (
        data.dropna(subset=["GOSE_3m_bin"])
        .groupby("subject_id")["GOSE_3m_bin"]
        .nunique()
    )
    if (outcome_conflicts > 1).any():
        raise ValueError(
            "Conflicting 3-month GOSE values found for participants: "
            f"{outcome_conflicts[outcome_conflicts > 1].index[:10].tolist()}"
        )

    duplicated = data.duplicated(
        ["subject_id", "timepoint", "metric", "roi"], keep=False
    )
    if duplicated.any():
        examples = (
            data.loc[
                duplicated,
                ["subject_id", "timepoint", "metric", "roi"],
            ]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            "Normative rows are not unique by participant x time point x "
            f"metric x ROI. Examples: {examples}"
        )

    return data


def load_top15_roi_list(
    path: Path, metrics: Sequence[str], top_n: int
) -> pd.DataFrame:
    roi_list = pd.read_csv(path)
    roi_list.columns = [str(column).strip() for column in roi_list.columns]
    require_columns(roi_list, ["metric", "roi"], str(path))

    roi_list = roi_list.copy()
    roi_list["metric"] = roi_list["metric"].map(norm_metric)
    roi_list["roi"] = roi_list["roi"].astype("string").str.strip()
    roi_list = roi_list.loc[roi_list["metric"].isin(metrics)].copy()

    if "selected_topN" in roi_list.columns:
        selected = roi_list["selected_topN"]
        if selected.dtype == bool:
            roi_list = roi_list.loc[selected].copy()
        else:
            roi_list = roi_list.loc[
                selected.astype(str).str.lower().isin(["true", "1", "yes"])
            ].copy()
    elif "metric_rank" in roi_list.columns:
        roi_list["metric_rank"] = pd.to_numeric(
            roi_list["metric_rank"], errors="coerce"
        )
        roi_list = roi_list.loc[
            roi_list["metric_rank"].le(top_n)
        ].copy()

    if "metric_rank" not in roi_list.columns:
        roi_list["metric_rank"] = (
            roi_list.groupby("metric").cumcount() + 1
        )

    roi_list = roi_list.sort_values(
        ["metric", "metric_rank", "roi"]
    ).drop_duplicates(["metric", "roi"])

    counts = roi_list.groupby("metric")["roi"].nunique()
    missing_metrics = [metric for metric in metrics if metric not in counts]
    if missing_metrics:
        raise ValueError(
            f"No ROI definitions found for metrics: {missing_metrics}"
        )
    incorrect = counts[counts != top_n]
    if not incorrect.empty:
        raise ValueError(
            f"Expected exactly {top_n} ROIs per metric; obtained "
            f"{incorrect.to_dict()}."
        )

    roi_list["roi_set"] = f"top{top_n}_per_metric_72h_3m"
    roi_list["roi_source_file"] = str(path)
    return roi_list


def mahalanobis_ledoit_wolf(
    control_matrix: pd.DataFrame,
    all_matrix: pd.DataFrame,
    min_controls: int,
    min_features: int,
) -> Dict:
    requested_rois = list(control_matrix.columns)
    valid_rois = []
    dropped_missing = []
    dropped_constant = []

    for roi in requested_rois:
        values = pd.to_numeric(control_matrix[roi], errors="coerce")
        if values.notna().sum() < min_controls:
            dropped_missing.append(roi)
            continue
        if values.nunique(dropna=True) < 2:
            dropped_constant.append(roi)
            continue
        valid_rois.append(roi)

    if len(valid_rois) < min_features:
        return {
            "status": f"too_few_features_after_filtering:{len(valid_rois)}",
            "distances": pd.Series(np.nan, index=all_matrix.index),
            "features_used": valid_rois,
            "dropped_missing_rois": dropped_missing,
            "dropped_constant_rois": dropped_constant,
            "shrinkage": np.nan,
            "n_complete_controls": 0,
            "control_mean_mahalanobis": np.nan,
            "control_sd_mahalanobis": np.nan,
        }

    controls = control_matrix[valid_rois].apply(
        pd.to_numeric, errors="coerce"
    )
    all_values = all_matrix[valid_rois].apply(
        pd.to_numeric, errors="coerce"
    )
    complete_controls = controls.dropna(axis=0, how="any")

    if len(complete_controls) < min_controls:
        return {
            "status": f"too_few_complete_controls:{len(complete_controls)}",
            "distances": pd.Series(np.nan, index=all_matrix.index),
            "features_used": valid_rois,
            "dropped_missing_rois": dropped_missing,
            "dropped_constant_rois": dropped_constant,
            "shrinkage": np.nan,
            "n_complete_controls": len(complete_controls),
            "control_mean_mahalanobis": np.nan,
            "control_sd_mahalanobis": np.nan,
        }

    complete_all = all_values.notna().all(axis=1)
    distances = pd.Series(np.nan, index=all_matrix.index, dtype=float)

    try:
        estimator = LedoitWolf(assume_centered=False)
        estimator.fit(complete_controls.to_numpy(dtype=float))
        if complete_all.any():
            squared = estimator.mahalanobis(
                all_values.loc[complete_all].to_numpy(dtype=float)
            )
            distances.loc[complete_all] = np.sqrt(np.maximum(squared, 0.0))

        control_distances = distances.reindex(complete_controls.index)
        return {
            "status": "ok",
            "distances": distances,
            "features_used": valid_rois,
            "dropped_missing_rois": dropped_missing,
            "dropped_constant_rois": dropped_constant,
            "shrinkage": float(estimator.shrinkage_),
            "n_complete_controls": len(complete_controls),
            "control_mean_mahalanobis": float(
                control_distances.mean(skipna=True)
            ),
            "control_sd_mahalanobis": float(
                control_distances.std(skipna=True, ddof=1)
            ),
        }
    except Exception as error:
        return {
            "status": (
                f"ledoit_wolf_failed:{type(error).__name__}:"
                f"{str(error)[:120]}"
            ),
            "distances": distances,
            "features_used": valid_rois,
            "dropped_missing_rois": dropped_missing,
            "dropped_constant_rois": dropped_constant,
            "shrinkage": np.nan,
            "n_complete_controls": len(complete_controls),
            "control_mean_mahalanobis": np.nan,
            "control_sd_mahalanobis": np.nan,
        }


def build_subject_scores(
    data: pd.DataFrame,
    roi_list: pd.DataFrame,
    metrics: Sequence[str],
    min_controls: int,
    min_features: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    score_frames = []
    reference_rows = []
    warning_rows = []

    metadata = data[
        [
            "subject_id",
            "timepoint",
            "group_label",
            "GOSE_3m_bin",
        ]
    ].drop_duplicates(["subject_id", "timepoint"])

    for metric in metrics:
        metric_rois = (
            roi_list.loc[roi_list["metric"].eq(metric)]
            .sort_values("metric_rank")["roi"]
            .astype(str)
            .tolist()
        )

        for timepoint in TP_ORDER:
            subset = data.loc[
                data["metric"].eq(metric)
                & data["timepoint"].eq(timepoint)
                & data["roi"].astype(str).isin(metric_rois),
                ["subject_id", "roi", "normative_z"],
            ].copy()

            matrix = subset.pivot(
                index="subject_id", columns="roi", values="normative_z"
            ).reindex(columns=metric_rois)
            meta = metadata.loc[
                metadata["timepoint"].eq(timepoint)
            ].set_index("subject_id")
            common = matrix.index.intersection(meta.index)
            matrix = matrix.loc[common]
            meta = meta.loc[common]

            control_ids = meta.index[
                meta["group_label"].astype(str).str.upper().eq("CONTROL")
            ]
            control_matrix = matrix.loc[
                matrix.index.intersection(control_ids)
            ]

            model = mahalanobis_ledoit_wolf(
                control_matrix=control_matrix,
                all_matrix=matrix,
                min_controls=min_controls,
                min_features=min_features,
            )
            if model["status"] != "ok":
                warning_rows.append(
                    {
                        "metric": metric,
                        "timepoint": timepoint,
                        "warning": model["status"],
                    }
                )

            reference_rows.append(
                {
                    "metric": metric,
                    "timepoint_code": timepoint,
                    "timepoint": TP_LABELS[timepoint],
                    "n_subjects_matrix": len(matrix),
                    "n_controls_available": len(control_matrix),
                    "n_complete_controls": model["n_complete_controls"],
                    "n_rois_requested": len(metric_rois),
                    "n_features_used": len(model["features_used"]),
                    "feature_to_complete_control_ratio": (
                        len(model["features_used"])
                        / model["n_complete_controls"]
                        if model["n_complete_controls"] > 0
                        else np.nan
                    ),
                    "ledoit_wolf_shrinkage": model["shrinkage"],
                    "control_mean_mahalanobis": model[
                        "control_mean_mahalanobis"
                    ],
                    "control_sd_mahalanobis": model[
                        "control_sd_mahalanobis"
                    ],
                    "status": model["status"],
                    "features_used": ";".join(model["features_used"]),
                    "dropped_missing_rois": ";".join(
                        model["dropped_missing_rois"]
                    ),
                    "dropped_constant_rois": ";".join(
                        model["dropped_constant_rois"]
                    ),
                }
            )

            scores = meta.reset_index().copy()
            scores["metric"] = metric
            scores["timepoint_code"] = timepoint
            scores["timepoint"] = TP_LABELS[timepoint]
            scores["roi_set"] = roi_list["roi_set"].iloc[0]
            scores["n_rois_requested"] = len(metric_rois)
            scores["n_features_used"] = len(model["features_used"])
            scores["MaD"] = model["distances"].reindex(
                scores["subject_id"]
            ).to_numpy(dtype=float)
            scores["MaD_squared"] = scores["MaD"] ** 2
            scores["mad_status"] = model["status"]
            score_frames.append(scores)

    return (
        pd.concat(score_frames, ignore_index=True),
        pd.DataFrame(reference_rows),
        pd.DataFrame(warning_rows),
    )


def analyse_mad_group_difference(
    scores: pd.DataFrame, min_per_group: int
) -> Dict:
    mtbi = scores.loc[
        scores["group_label"]
        .astype(str)
        .str.upper()
        .isin(["TBI", "MTBI", "MTBI/TBI"])
    ].dropna(subset=["MaD", "GOSE_3m_bin"])
    mtbi = mtbi.loc[mtbi["GOSE_3m_bin"].isin([0, 1])]

    poor = mtbi.loc[mtbi["GOSE_3m_bin"].eq(0), "MaD"].to_numpy(
        dtype=float
    )
    good = mtbi.loc[mtbi["GOSE_3m_bin"].eq(1), "MaD"].to_numpy(
        dtype=float
    )

    result = {
        "n_total": len(mtbi),
        "n_poor_GOSE_le_7": len(poor),
        "n_good_GOSE_8": len(good),
        "mean_MaD_poor_GOSE_le_7": (
            float(np.mean(poor)) if len(poor) else np.nan
        ),
        "mean_MaD_good_GOSE_8": (
            float(np.mean(good)) if len(good) else np.nan
        ),
        "median_MaD_poor_GOSE_le_7": (
            float(np.median(poor)) if len(poor) else np.nan
        ),
        "median_MaD_good_GOSE_8": (
            float(np.median(good)) if len(good) else np.nan
        ),
        "mean_difference_poor_minus_good": (
            float(np.mean(poor) - np.mean(good))
            if len(poor) and len(good)
            else np.nan
        ),
        "mannwhitney_U_poor": np.nan,
        "cliffs_delta_poor_minus_good": np.nan,
        "auc_GOSE_le_7_positive": np.nan,
        "p_mw": np.nan,
        "estimable": False,
        "test_status": "not_run",
    }

    if len(poor) < min_per_group or len(good) < min_per_group:
        result["test_status"] = (
            f"too_few_per_group:min_per_group={min_per_group}"
        )
        return result

    test = stats.mannwhitneyu(
        poor, good, alternative="two-sided", method="auto"
    )
    auc = float(test.statistic / (len(poor) * len(good)))
    delta = float(2.0 * auc - 1.0)
    result.update(
        {
            "mannwhitney_U_poor": float(test.statistic),
            "cliffs_delta_poor_minus_good": delta,
            "auc_GOSE_le_7_positive": auc,
            "p_mw": float(test.pvalue),
            "estimable": True,
            "test_status": "ok",
        }
    )
    return result


def run_tests(
    scores: pd.DataFrame,
    references: pd.DataFrame,
    metrics: Sequence[str],
    min_per_group: int,
) -> pd.DataFrame:
    rows = []
    for timepoint in TP_ORDER:
        for metric in metrics:
            subset = scores.loc[
                scores["timepoint_code"].eq(timepoint)
                & scores["metric"].eq(metric)
            ]
            result = analyse_mad_group_difference(
                subset, min_per_group=min_per_group
            )
            reference = references.loc[
                references["timepoint_code"].eq(timepoint)
                & references["metric"].eq(metric)
            ]
            if len(reference) != 1:
                raise RuntimeError(
                    f"Expected one reference row for {metric} "
                    f"{TP_LABELS[timepoint]}; found {len(reference)}."
                )
            reference_row = reference.iloc[0]
            result.update(
                {
                    "metric": metric,
                    "timepoint_code": timepoint,
                    "timepoint": TP_LABELS[timepoint],
                    "n_controls_available": reference_row[
                        "n_controls_available"
                    ],
                    "n_complete_controls": reference_row[
                        "n_complete_controls"
                    ],
                    "n_rois_requested": reference_row[
                        "n_rois_requested"
                    ],
                    "n_features_used": reference_row["n_features_used"],
                    "ledoit_wolf_shrinkage": reference_row[
                        "ledoit_wolf_shrinkage"
                    ],
                    "mad_model_status": reference_row["status"],
                }
            )
            rows.append(result)

    results = pd.DataFrame(rows)
    if len(results) != PLANNED_FAMILY_SIZE:
        raise RuntimeError(
            f"Expected {PLANNED_FAMILY_SIZE} MaD tests; obtained "
            f"{len(results)}."
        )

    results["q_bh_6test_family"] = apply_bh_planned_family(
        results["p_mw"], family_size=PLANNED_FAMILY_SIZE
    )
    results["fdr_sig"] = results["q_bh_6test_family"].lt(0.05)
    results["direction"] = np.where(
        results["cliffs_delta_poor_minus_good"].gt(0),
        "GOSE<=7 higher MaD",
        np.where(
            results["cliffs_delta_poor_minus_good"].lt(0),
            "GOSE8 higher MaD",
            "no difference",
        ),
    )

    estimable = results["estimable"]
    identity_error = (
        results.loc[estimable, "cliffs_delta_poor_minus_good"]
        - (
            2.0
            * results.loc[estimable, "auc_GOSE_le_7_positive"]
            - 1.0
        )
    ).abs()
    if (identity_error > 1e-12).any():
        raise RuntimeError("Internal AUC/Cliff's delta direction check failed.")

    return results


def main() -> None:
    args = parse_args()
    norm_root = (
        args.template_root
        / "normative_modelling_baseline_forward_crosssectional_MRupdate"
    )
    normative_csv = (
        args.normative_csv
        if args.normative_csv is not None
        else norm_root / "normative_zscores_all_metrics_long.csv"
    )
    roi_list_path = (
        args.roi_list
        if args.roi_list is not None
        else norm_root
        / "fixed_top15_per_metric_rois_72h_3m_MRupdate.csv"
    )
    outdir = (
        args.outdir
        if args.outdir is not None
        else norm_root / "secondary_MaD_GOSE_3m_72h_3m"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    metrics = [norm_metric(metric) for metric in args.metrics]
    unknown = sorted(set(metrics) - set(METRIC_ORDER))
    if unknown:
        raise ValueError(f"Unsupported metrics: {unknown}")

    print("=== MaD analysis of 3-month GOSE: 72 h and 3 m imaging ===")
    print(f"normative_csv : {normative_csv}")
    print(f"roi_list      : {roi_list_path}")
    print(f"outdir        : {outdir}")
    print(f"metrics       : {metrics}")
    print(f"planned tests : {PLANNED_FAMILY_SIZE}")
    print("delta/AUC     : GOSE<=7 minus GOSE8 / GOSE<=7 positive")
    print("===========================================================")

    if not normative_csv.is_file():
        raise FileNotFoundError(f"Normative CSV not found: {normative_csv}")
    if not roi_list_path.is_file():
        raise FileNotFoundError(f"ROI-list CSV not found: {roi_list_path}")

    data = load_normative(normative_csv, gose_column=args.gose_column)
    roi_list = load_top15_roi_list(
        roi_list_path, metrics=metrics, top_n=args.top_n
    )

    roi_path = outdir / "mad_gose3_roi_list_used.csv"
    roi_list.to_csv(roi_path, index=False)
    print(f"[saved] {roi_path}")

    scores, references, warnings = build_subject_scores(
        data=data,
        roi_list=roi_list,
        metrics=metrics,
        min_controls=args.min_controls,
        min_features=args.min_features,
    )
    results = run_tests(
        scores=scores,
        references=references,
        metrics=metrics,
        min_per_group=args.min_per_group,
    )

    scores_path = outdir / "mad_gose3_subject_scores.csv"
    references_path = outdir / "mad_gose3_control_reference_summary.csv"
    results_path = outdir / "mad_gose3_results.csv"
    significant_path = outdir / "mad_gose3_FDR_q05.csv"
    warnings_path = outdir / "mad_gose3_warnings.csv"

    scores.to_csv(scores_path, index=False)
    references.to_csv(references_path, index=False)
    results.to_csv(results_path, index=False)
    results.loc[results["fdr_sig"]].to_csv(significant_path, index=False)
    warnings.to_csv(warnings_path, index=False)

    for path in [
        scores_path,
        references_path,
        results_path,
        significant_path,
        warnings_path,
    ]:
        print(f"[saved] {path}")

    display_columns = [
        "metric",
        "timepoint",
        "n_poor_GOSE_le_7",
        "n_good_GOSE_8",
        "cliffs_delta_poor_minus_good",
        "auc_GOSE_le_7_positive",
        "p_mw",
        "q_bh_6test_family",
        "fdr_sig",
        "direction",
    ]
    print("\n=== MaD RESULTS ===")
    print(
        results[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6g}",
        )
    )
    print("[DONE]")


if __name__ == "__main__":
    main()
