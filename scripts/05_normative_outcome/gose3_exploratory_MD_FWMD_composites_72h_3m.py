#!/usr/bin/env python3
"""
Exploratory MD and FW-MD composite associations with 3-month GOSE.

Scientific scope
----------------
This analysis is deliberately separate from the primary FD/FA/FW-FA family.

Metrics:
    MD and FW-MD

Imaging time points:
    72 hours and 3 months only

Outcome:
    GOSE_bin = 0: GOSE <= 7
    GOSE_bin = 1: GOSE 8

Composite definition
--------------------
For each metric and ROI, weights and direction signs are read from a ranking
file derived from 72-hour and 3-month case-control effects only:

    weight_r = mean_t(abs(d_rt))
    direction_r = -sign(mean_t(d_rt))

where positive d means controls > mTBI. The all-ROI weighted, direction-aligned
score is:

    sum_r(weight_r * direction_r * normative_z_r) / sum_r(weight_r)

Higher scores therefore indicate greater deviation in the mTBI-associated
direction.

Effect direction
----------------
Cliff's delta is defined as GOSE <= 7 minus GOSE 8.
GOSE <= 7 is the positive ROC class.

Thus:
    positive delta and AUC > 0.5 indicate higher mTBI-aligned composite scores
    among participants with incomplete recovery.

Multiplicity
------------
BH-FDR is applied across the fixed four-test exploratory family:

    2 metrics x 2 imaging time points = 4 tests

Inputs
------
--normative-csv:
    Long-format ROI-level normative Z-scores.

--rankings-csv:
    All-ROI rankings/weights derived from 72-hour and 3-month case-control
    effects. Required columns:
        metric, roi, mean_effect, mean_abs_effect
    If n_timepoints is present, every retained ROI must have n_timepoints = 2.

--dm-72h and --dm-3m:
    Time-point-specific design matrices containing:
        subject_id, groups, GOSE_bin

Outputs
-------
gose3_exploratory_MD_FWMD_subject_scores.csv
gose3_exploratory_MD_FWMD_weights_used.csv
gose3_exploratory_MD_FWMD_results.csv
gose3_exploratory_MD_FWMD_design_summary.csv
gose3_exploratory_MD_FWMD_figure.png
gose3_exploratory_MD_FWMD_figure.tiff  (with --save-tiff)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT_DEFAULT = Path(
    "/path/to/"
    "mTBI_Trondheim"
)
NORM_DEFAULT = (
    ROOT_DEFAULT
    / "normative_modelling_baseline_forward_crosssectional_MRupdate"
)

METRIC_ORDER = ["MD", "FWMD"]
METRIC_LABEL = {"MD": "MD", "FWMD": "FW-MD"}

TP_ORDER = ["00-admission", "03-months"]
TP_LABEL = {"00-admission": "72 h", "03-months": "3 m"}

PLANNED_FAMILY_SIZE = len(METRIC_ORDER) * len(TP_ORDER)

METRIC_ALIASES = {
    "MD": "MD",
    "FWMD": "FWMD",
    "FW-MD": "FWMD",
    "FW_MD": "FWMD",
    "FREEWATERMD": "FWMD",
    "FREE-WATER-MD": "FWMD",
    "FREE_WATER_MD": "FWMD",
}

TIMEPOINT_ALIASES = {
    "00-admission": "00-admission",
    "00_admission": "00-admission",
    "00admission": "00-admission",
    "admission": "00-admission",
    "baseline": "00-admission",
    "72h": "00-admission",
    "72 h": "00-admission",
    "72hours": "00-admission",
    "72 hours": "00-admission",
    "03-months": "03-months",
    "03_months": "03-months",
    "03months": "03-months",
    "3m": "03-months",
    "3 m": "03-months",
    "3months": "03-months",
    "3 months": "03-months",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exploratory MD/FW-MD all-ROI composite associations with "
            "3-month GOSE."
        )
    )
    parser.add_argument(
        "--normative-csv",
        type=Path,
        default=NORM_DEFAULT / "normative_zscores_all_metrics_long.csv",
    )
    parser.add_argument(
        "--rankings-csv",
        type=Path,
        default=(
            NORM_DEFAULT
            / "fixed_top15_per_metric_all_roi_rankings_72h_3m_MRupdate.csv"
        ),
    )
    parser.add_argument(
        "--dm-72h",
        type=Path,
        default=(
            ROOT_DEFAULT
            / "00-admission/template_space/fod_template/"
            "design_matrix_00admission_modelarray_exluded_FA_v2_with_GOSE_bin.csv"
        ),
    )
    parser.add_argument(
        "--dm-3m",
        type=Path,
        default=(
            ROOT_DEFAULT
            / "03-months/template_space/fod_template/"
            "design_matrix_03months_modelarray_exluded_FA_v2_with_GOSE_bin.csv"
        ),
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=NORM_DEFAULT / "gose3_exploratory_MD_FWMD_72h_3m",
    )
    parser.add_argument(
        "--z-col",
        default=None,
        help=(
            "ROI Z-score column. By default the script tries normative_z, "
            "z_score, zscore, and Z."
        ),
    )
    parser.add_argument(
        "--min-per-group",
        type=int,
        default=3,
        help="Minimum participants per GOSE group required for a test.",
    )
    parser.add_argument("--save-tiff", action="store_true")
    parser.add_argument("--tiff-dpi", type=int, default=600)
    return parser.parse_args()


def normalise_subject_id(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def normalise_metric(value):
    if pd.isna(value):
        return pd.NA
    text = re.sub(r"\s+", "", str(value).strip().upper())
    return METRIC_ALIASES.get(text, text)


def normalise_timepoint(value):
    if pd.isna(value):
        return pd.NA
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    return TIMEPOINT_ALIASES.get(text, str(value).strip())


def require_columns(
    dataframe: pd.DataFrame,
    required: list[str],
    source: str,
) -> None:
    missing = sorted(set(required).difference(dataframe.columns))
    if missing:
        raise KeyError(f"{source} is missing required columns: {missing}")


def identify_z_column(
    dataframe: pd.DataFrame,
    explicit: str | None,
    source: str,
) -> str:
    if explicit is not None:
        if explicit not in dataframe.columns:
            raise KeyError(
                f"{source}: requested Z-score column {explicit!r} was not found."
            )
        return explicit

    for candidate in ["normative_z", "z_score", "zscore", "Z", "z"]:
        if candidate in dataframe.columns:
            return candidate

    raise KeyError(
        f"{source}: could not identify the ROI Z-score column. "
        "Use --z-col to specify it."
    )


def load_rankings(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Rankings CSV not found: {path}")

    rankings = pd.read_csv(path)
    rankings.columns = [str(column).strip() for column in rankings.columns]

    require_columns(
        rankings,
        ["metric", "roi", "mean_effect", "mean_abs_effect"],
        str(path),
    )

    rankings = rankings.copy()
    rankings["metric"] = rankings["metric"].map(normalise_metric)
    rankings["roi"] = rankings["roi"].astype("string").str.strip()
    rankings["mean_effect"] = pd.to_numeric(
        rankings["mean_effect"], errors="coerce"
    )
    rankings["mean_abs_effect"] = pd.to_numeric(
        rankings["mean_abs_effect"], errors="coerce"
    )

    rankings = rankings.loc[
        rankings["metric"].isin(METRIC_ORDER)
    ].copy()

    if rankings.empty:
        raise ValueError(
            "The rankings file contains no MD or FW-MD rows after "
            "metric-name normalisation."
        )

    duplicated = rankings.duplicated(["metric", "roi"], keep=False)
    if duplicated.any():
        examples = (
            rankings.loc[duplicated, ["metric", "roi"]]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            "Rankings are not unique by metric and ROI. "
            f"Examples: {examples}"
        )

    missing_metrics = [
        metric
        for metric in METRIC_ORDER
        if rankings.loc[rankings["metric"].eq(metric)].empty
    ]
    if missing_metrics:
        raise ValueError(
            f"Rankings are missing required metrics: {missing_metrics}"
        )

    if "n_timepoints" in rankings.columns:
        rankings["n_timepoints"] = pd.to_numeric(
            rankings["n_timepoints"], errors="coerce"
        )
        invalid = rankings["n_timepoints"].ne(2)
        if invalid.any():
            examples = (
                rankings.loc[
                    invalid,
                    ["metric", "roi", "n_timepoints"],
                ]
                .head(10)
                .to_dict("records")
            )
            raise ValueError(
                "The rankings file is not restricted to ROIs estimable at "
                "both 72 hours and 3 months. Examples: "
                f"{examples}"
            )

    invalid_weight = (
        rankings["mean_abs_effect"].isna()
        | rankings["mean_abs_effect"].le(0)
    )
    invalid_effect = rankings["mean_effect"].isna()

    if invalid_weight.any() or invalid_effect.any():
        bad = rankings.loc[
            invalid_weight | invalid_effect,
            ["metric", "roi", "mean_effect", "mean_abs_effect"],
        ].head(10)
        raise ValueError(
            "Rankings contain missing/non-positive weights or missing signed "
            f"effects. Examples:\n{bad.to_string(index=False)}"
        )

    # Positive case-control d = controls > mTBI, hence the mTBI-associated
    # direction is negative. For a zero mean effect, retain the historical
    # fallback of -1, although zero effects should not normally occur here.
    case_control_sign = np.sign(rankings["mean_effect"])
    case_control_sign = case_control_sign.mask(case_control_sign.eq(0), 1.0)
    rankings["mtbi_direction_sign"] = -case_control_sign
    rankings["weight"] = rankings["mean_abs_effect"]

    counts = rankings.groupby("metric")["roi"].nunique()
    if (counts < 2).any():
        raise ValueError(
            "Each metric requires at least two ranked ROIs. "
            f"Counts: {counts.to_dict()}"
        )

    keep = [
        "metric",
        "roi",
        "mean_effect",
        "mean_abs_effect",
        "mtbi_direction_sign",
        "weight",
    ]
    optional = [
        "metric_rank",
        "n_timepoints",
        "direction_consistency",
        "n_positive",
        "n_negative",
        "ranking_source",
    ]
    keep.extend([column for column in optional if column in rankings.columns])

    return rankings[keep].sort_values(
        ["metric", "roi"]
    ).reset_index(drop=True)


def load_normative(
    path: Path,
    z_col: str | None,
) -> tuple[pd.DataFrame, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Normative CSV not found: {path}")

    data = pd.read_csv(path)
    data.columns = [str(column).strip() for column in data.columns]

    require_columns(
        data,
        ["subject_id", "timepoint", "metric", "roi"],
        str(path),
    )
    z_column = identify_z_column(data, z_col, str(path))

    data = data[
        ["subject_id", "timepoint", "metric", "roi", z_column]
    ].copy()
    data.rename(columns={z_column: "normative_z"}, inplace=True)

    data["subject_id"] = normalise_subject_id(data["subject_id"])
    data["timepoint"] = data["timepoint"].map(normalise_timepoint)
    data["metric"] = data["metric"].map(normalise_metric)
    data["roi"] = data["roi"].astype("string").str.strip()
    data["normative_z"] = pd.to_numeric(
        data["normative_z"], errors="coerce"
    )

    data = data.loc[
        data["timepoint"].isin(TP_ORDER)
        & data["metric"].isin(METRIC_ORDER)
        & data["subject_id"].notna()
        & data["roi"].notna()
    ].copy()

    duplicated = data.duplicated(
        ["subject_id", "timepoint", "metric", "roi"],
        keep=False,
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
            "Normative rows are not unique by participant, time point, "
            f"metric and ROI. Examples: {examples}"
        )

    if data.empty:
        raise ValueError(
            "No eligible MD/FW-MD normative Z-score rows remained."
        )

    return data, z_column


def build_subject_scores(
    normative: pd.DataFrame,
    rankings: pd.DataFrame,
) -> pd.DataFrame:
    merged = normative.merge(
        rankings,
        on=["metric", "roi"],
        how="inner",
        validate="many_to_one",
    )
    merged = merged.dropna(subset=["normative_z"]).copy()

    if merged.empty:
        raise ValueError(
            "No normative rows matched the MD/FW-MD ranking definitions. "
            "Check metric and ROI naming."
        )

    merged["aligned_z"] = (
        merged["normative_z"] * merged["mtbi_direction_sign"]
    )
    merged["weighted_aligned_z"] = (
        merged["aligned_z"] * merged["weight"]
    )

    expected_rois = rankings.groupby("metric")["roi"].nunique().to_dict()

    score_rows = []
    group_columns = ["subject_id", "timepoint", "metric"]
    for (subject_id, timepoint, metric), subset in merged.groupby(
        group_columns,
        sort=True,
    ):
        weights = subset["weight"].to_numpy(dtype=float)
        values = subset["aligned_z"].to_numpy(dtype=float)
        valid = np.isfinite(weights) & np.isfinite(values) & (weights > 0)

        if valid.sum() == 0:
            composite = np.nan
        else:
            composite = float(
                np.sum(weights[valid] * values[valid])
                / np.sum(weights[valid])
            )

        score_rows.append(
            {
                "subject_id": subject_id,
                "timepoint": timepoint,
                "timepoint_label": TP_LABEL[timepoint],
                "metric": metric,
                "metric_label": METRIC_LABEL[metric],
                "roi_set": "allROI_per_metric",
                "weighted_mean_aligned_z": composite,
                "n_rois_available": int(valid.sum()),
                "expected_n_rois": int(expected_rois[metric]),
                "roi_coverage_fraction": (
                    float(valid.sum() / expected_rois[metric])
                    if expected_rois[metric] > 0
                    else np.nan
                ),
            }
        )

    scores = pd.DataFrame(score_rows)

    duplicated = scores.duplicated(
        ["subject_id", "timepoint", "metric"],
        keep=False,
    )
    if duplicated.any():
        raise RuntimeError(
            "Internal error: subject scores are not unique by participant, "
            "time point and metric."
        )

    for metric in METRIC_ORDER:
        for timepoint in TP_ORDER:
            if scores.loc[
                scores["metric"].eq(metric)
                & scores["timepoint"].eq(timepoint)
            ].empty:
                raise ValueError(
                    f"No subject scores were produced for "
                    f"{TP_LABEL[timepoint]} {METRIC_LABEL[metric]}."
                )

    return scores


def load_design_matrix(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} design matrix not found: {path}")

    design = pd.read_csv(path)
    require_columns(
        design,
        ["subject_id", "groups", "GOSE_bin"],
        f"{label} design matrix ({path})",
    )

    design = design.copy()
    design["subject_id"] = normalise_subject_id(design["subject_id"])
    design["groups"] = pd.to_numeric(design["groups"], errors="coerce")
    design["GOSE_bin"] = pd.to_numeric(
        design["GOSE_bin"], errors="coerce"
    )

    invalid_groups = sorted(
        set(design.loc[design["groups"].notna(), "groups"].unique())
        - {-1, 1}
    )
    if invalid_groups:
        raise ValueError(
            f"{label}: groups must use -1=mTBI and 1=control; "
            f"found {invalid_groups}."
        )

    invalid_outcome = sorted(
        set(
            design.loc[
                design["GOSE_bin"].notna(),
                "GOSE_bin",
            ].unique()
        )
        - {0, 1}
    )
    if invalid_outcome:
        raise ValueError(
            f"{label}: GOSE_bin must contain only 0, 1, or missing; "
            f"found {invalid_outcome}."
        )

    if "GOSE_3months" in design.columns:
        raw = pd.to_numeric(
            design["GOSE_3months"], errors="coerce"
        )
        observed = raw.notna() & design["GOSE_bin"].notna()
        expected = np.where(raw.eq(8), 1.0, 0.0)
        mismatch = observed & ~np.isclose(
            design["GOSE_bin"],
            expected,
            equal_nan=True,
        )
        if mismatch.any():
            examples = design.loc[
                mismatch,
                ["subject_id", "GOSE_3months", "GOSE_bin"],
            ].head(10)
            raise ValueError(
                f"{label}: inconsistent 3-month GOSE coding. Examples:\n"
                f"{examples.to_string(index=False)}"
            )

    duplicated = design["subject_id"].duplicated(keep=False)
    if duplicated.any():
        examples = design.loc[
            duplicated,
            "subject_id",
        ].head(10).tolist()
        raise ValueError(
            f"{label}: duplicate participant rows found. "
            f"Examples: {examples}"
        )

    return design[
        ["subject_id", "groups", "GOSE_bin"]
    ].copy()


def apply_bh_planned_family(
    p_values: pd.Series,
    family_size: int,
) -> np.ndarray:
    values = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)

    if not valid.any():
        return adjusted

    finite_values = values[valid]
    order = np.argsort(finite_values)
    ranked = (
        finite_values[order]
        * family_size
        / np.arange(1, len(finite_values) + 1)
    )
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)

    restored = np.empty_like(ranked)
    restored[order] = ranked
    adjusted[valid] = restored
    return adjusted


def analyse_associations(
    scores: pd.DataFrame,
    design_map: dict[str, pd.DataFrame],
    min_per_group: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    summary_rows = []

    for timepoint in TP_ORDER:
        design = design_map[timepoint]
        mtbi = design.loc[
            design["groups"].eq(-1),
            ["subject_id", "GOSE_bin"],
        ].copy()

        for metric in METRIC_ORDER:
            metric_scores = scores.loc[
                scores["timepoint"].eq(timepoint)
                & scores["metric"].eq(metric),
                [
                    "subject_id",
                    "weighted_mean_aligned_z",
                    "n_rois_available",
                    "expected_n_rois",
                    "roi_coverage_fraction",
                ],
            ]

            merged = mtbi.merge(
                metric_scores,
                on="subject_id",
                how="inner",
                validate="one_to_one",
            )
            merged = merged.dropna(
                subset=["GOSE_bin", "weighted_mean_aligned_z"]
            ).copy()

            poor = merged.loc[
                merged["GOSE_bin"].eq(0),
                "weighted_mean_aligned_z",
            ].to_numpy(dtype=float)
            good = merged.loc[
                merged["GOSE_bin"].eq(1),
                "weighted_mean_aligned_z",
            ].to_numpy(dtype=float)

            row = {
                "timepoint_code": timepoint,
                "timepoint": TP_LABEL[timepoint],
                "metric": metric,
                "metric_label": METRIC_LABEL[metric],
                "n_total": len(merged),
                "n_GOSE_le_7": len(poor),
                "n_GOSE_8": len(good),
                "mean_GOSE_le_7": (
                    float(np.mean(poor)) if len(poor) else np.nan
                ),
                "sd_GOSE_le_7": (
                    float(np.std(poor, ddof=1)) if len(poor) > 1 else np.nan
                ),
                "median_GOSE_le_7": (
                    float(np.median(poor)) if len(poor) else np.nan
                ),
                "mean_GOSE_8": (
                    float(np.mean(good)) if len(good) else np.nan
                ),
                "sd_GOSE_8": (
                    float(np.std(good, ddof=1)) if len(good) > 1 else np.nan
                ),
                "median_GOSE_8": (
                    float(np.median(good)) if len(good) else np.nan
                ),
                "mannwhitney_U_poor": np.nan,
                "cliffs_delta_poor_minus_good": np.nan,
                "auc_GOSE_le_7_positive": np.nan,
                "p_mw": np.nan,
                "estimable": False,
            }

            if (
                len(poor) >= min_per_group
                and len(good) >= min_per_group
            ):
                u_poor, p_value = stats.mannwhitneyu(
                    poor,
                    good,
                    alternative="two-sided",
                    method="auto",
                )
                auc = float(
                    u_poor / (len(poor) * len(good))
                )
                delta = float(2.0 * auc - 1.0)

                row.update(
                    {
                        "mannwhitney_U_poor": float(u_poor),
                        "cliffs_delta_poor_minus_good": delta,
                        "auc_GOSE_le_7_positive": auc,
                        "p_mw": float(p_value),
                        "estimable": True,
                    }
                )

            rows.append(row)
            summary_rows.append(
                {
                    "timepoint_code": timepoint,
                    "timepoint": TP_LABEL[timepoint],
                    "metric": metric,
                    "n_design_mtbi": len(mtbi),
                    "n_design_GOSE_observed": int(
                        mtbi["GOSE_bin"].notna().sum()
                    ),
                    "n_scores_available": int(
                        metric_scores[
                            "weighted_mean_aligned_z"
                        ].notna().sum()
                    ),
                    "n_analytic": len(merged),
                    "mean_roi_coverage": (
                        float(merged["roi_coverage_fraction"].mean())
                        if len(merged)
                        else np.nan
                    ),
                    "minimum_roi_coverage": (
                        float(merged["roi_coverage_fraction"].min())
                        if len(merged)
                        else np.nan
                    ),
                }
            )

    results = pd.DataFrame(rows)
    if len(results) != PLANNED_FAMILY_SIZE:
        raise RuntimeError(
            f"Expected {PLANNED_FAMILY_SIZE} planned tests; "
            f"obtained {len(results)}."
        )

    results["q_bh_exploratory_4test"] = apply_bh_planned_family(
        results["p_mw"],
        family_size=PLANNED_FAMILY_SIZE,
    )
    results["fdr_sig_exploratory_4test"] = (
        results["q_bh_exploratory_4test"].lt(0.05)
    )

    estimable = results["estimable"]
    identity_error = (
        results.loc[
            estimable,
            "cliffs_delta_poor_minus_good",
        ]
        - (
            2.0
            * results.loc[
                estimable,
                "auc_GOSE_le_7_positive",
            ]
            - 1.0
        )
    ).abs()
    if (identity_error > 1e-12).any():
        raise RuntimeError(
            "Internal AUC/Cliff's delta direction check failed."
        )

    return results, pd.DataFrame(summary_rows)


def add_significance_stars(
    axis,
    x_positions,
    values,
    significance,
) -> None:
    for x_value, value, significant in zip(
        x_positions,
        values,
        significance,
    ):
        if not significant or not np.isfinite(value):
            continue
        offset = 0.025 if value >= 0 else -0.025
        axis.text(
            x_value,
            value + offset,
            "★",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontweight="bold",
        )


def plot_results(
    results: pd.DataFrame,
    outdir: Path,
    save_tiff: bool,
    tiff_dpi: int,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    x = np.arange(len(TP_ORDER))
    width = 0.32
    offsets = [-width / 2, width / 2]

    for metric, offset in zip(METRIC_ORDER, offsets):
        subset = (
            results.loc[results["metric"].eq(metric)]
            .set_index("timepoint_code")
            .reindex(TP_ORDER)
        )
        delta = subset[
            "cliffs_delta_poor_minus_good"
        ].to_numpy(dtype=float)
        auc = subset[
            "auc_GOSE_le_7_positive"
        ].to_numpy(dtype=float)
        significant = subset[
            "fdr_sig_exploratory_4test"
        ].fillna(False).to_numpy(dtype=bool)

        axes[0].bar(
            x + offset,
            delta,
            width * 0.9,
            label=METRIC_LABEL[metric],
        )
        axes[1].bar(
            x + offset,
            auc,
            width * 0.9,
            label=METRIC_LABEL[metric],
        )
        add_significance_stars(
            axes[0],
            x + offset,
            delta,
            significant,
        )
        add_significance_stars(
            axes[1],
            x + offset,
            auc,
            significant,
        )

    axes[0].axhline(0, linewidth=0.8)
    axes[0].set_ylim(-1, 1)
    axes[0].set_ylabel(
        "Cliff's δ (GOSE ≤7 minus GOSE 8)"
    )
    axes[0].set_title("Effect size", loc="left")

    axes[1].axhline(0.5, linewidth=0.8, linestyle=":")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("AUC (GOSE ≤7 positive)")
    axes[1].set_title("Raw-score discrimination", loc="left")

    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(
            [TP_LABEL[timepoint] for timepoint in TP_ORDER]
        )
        axis.grid(True, axis="y", alpha=0.2, linestyle=":")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False)

    figure.suptitle(
        "Exploratory MD and FW-MD composites versus 3-month GOSE\n"
        "BH-FDR across four tests",
        fontweight="bold",
    )
    figure.tight_layout(rect=[0, 0, 1, 0.92])

    png_path = outdir / "gose3_exploratory_MD_FWMD_figure.png"
    figure.savefig(
        png_path,
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    print(f"[saved] {png_path}")

    if save_tiff:
        tiff_path = (
            outdir / "gose3_exploratory_MD_FWMD_figure.tiff"
        )
        figure.savefig(
            tiff_path,
            dpi=tiff_dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        print(f"[saved] {tiff_path}")

    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print("[info] Exploratory family: MD and FW-MD at 72 h and 3 m")
    print("[info] Outcome: GOSE_bin; 0=GOSE<=7, 1=GOSE8")
    print(
        "[info] Positive delta/AUC>0.5 = higher aligned score in GOSE<=7"
    )
    print(f"[info] normative CSV: {args.normative_csv}")
    print(f"[info] rankings CSV:  {args.rankings_csv}")
    print(f"[info] 72 h design:    {args.dm_72h}")
    print(f"[info] 3 m design:     {args.dm_3m}")
    print(f"[info] output:         {args.outdir}")

    rankings = load_rankings(args.rankings_csv)
    normative, z_column = load_normative(
        args.normative_csv,
        args.z_col,
    )
    print(f"[info] ROI Z-score column: {z_column}")

    scores = build_subject_scores(normative, rankings)

    design_map = {
        "00-admission": load_design_matrix(args.dm_72h, "72 h"),
        "03-months": load_design_matrix(args.dm_3m, "3 m"),
    }

    results, design_summary = analyse_associations(
        scores=scores,
        design_map=design_map,
        min_per_group=args.min_per_group,
    )

    score_path = (
        args.outdir
        / "gose3_exploratory_MD_FWMD_subject_scores.csv"
    )
    weight_path = (
        args.outdir
        / "gose3_exploratory_MD_FWMD_weights_used.csv"
    )
    result_path = (
        args.outdir
        / "gose3_exploratory_MD_FWMD_results.csv"
    )
    summary_path = (
        args.outdir
        / "gose3_exploratory_MD_FWMD_design_summary.csv"
    )

    scores.to_csv(score_path, index=False)
    rankings.to_csv(weight_path, index=False)
    results.to_csv(result_path, index=False)
    design_summary.to_csv(summary_path, index=False)

    for path in [
        score_path,
        weight_path,
        result_path,
        summary_path,
    ]:
        print(f"[saved] {path}")

    print("\n=== EXPLORATORY MD/FW-MD ASSOCIATIONS ===")
    display_columns = [
        "timepoint",
        "metric_label",
        "n_GOSE_le_7",
        "n_GOSE_8",
        "cliffs_delta_poor_minus_good",
        "auc_GOSE_le_7_positive",
        "p_mw",
        "q_bh_exploratory_4test",
        "fdr_sig_exploratory_4test",
    ]
    print(
        results[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6g}",
        )
    )

    plot_results(
        results=results,
        outdir=args.outdir,
        save_tiff=args.save_tiff,
        tiff_dpi=args.tiff_dpi,
    )

    print("[DONE]")


if __name__ == "__main__":
    main()
