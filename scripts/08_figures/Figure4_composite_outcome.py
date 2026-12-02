#!/usr/bin/env python3
"""
Figure 4: Direction-aligned diffusion composites and 3-month GOSE outcome.

Final analysis:
  • 72-hour and 3-month imaging only
  • FD, FA, and FW-FA all-ROI direction-aligned composites
  • mTBI participants only, defined by groups == -1 in the matching design matrix
  • 3-month GOSE taken from the time-point-specific design matrices
  • GOSE <=7 is the positive/incomplete-recovery class
  • Cliff's delta is oriented as GOSE <=7 minus GOSE 8
  • Benjamini-Hochberg correction is applied across the six eligible tests
  • ROC curves are descriptive and are not cross-validated
  • 95% CIs for AUC and Cliff's delta: percentile bootstrap (default 5000
    resamples), stratified by outcome group; delta CI = 2 * AUC CI - 1
  • Stars: two-sided Mann-Whitney U, BH-FDR q < 0.05; white bars are medians

The subject-score CSV contains controls as well as participants with mTBI.
Therefore, the script requires the 72-hour and 3-month design matrices and
merges their mTBI-only GOSE cohorts by subject_id before calculating any
statistics or drawing the figure.

python /path/to/mTBI_Trondheim/scripts/plots/composite_scores/Figure4_combined_composite_outcome.py \
  --scores-csv /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/secondary_composite_GOSE_3m_72h_3m/composite_robustness_subject_scores.csv \
  --dm-72h /path/to/mTBI_Trondheim/00-admission/template_space/fod_template/JHU_space/design_matrix_00admission_with_LOC.csv \
  --dm-3m /path/to/mTBI_Trondheim/03-months/template_space/fod_template/JHU_space/design_matrix_03months_with_LOC.csv \
  --outdir /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/figures/outcome_figure \
  --output-prefix Figure4_direction_aligned_composites_3m_GOSE \
  --png-dpi 300 \
  --save-tiff \
  --tiff-dpi 600 \
  --strict-final-values
"""

from __future__ import annotations

from pathlib import Path
import argparse
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
ROOT = Path("/path/to/mTBI_Trondheim")
NORM = ROOT / "normative_modelling_baseline_forward_crosssectional_MRupdate"
COMP_DIR = NORM / "secondary_composite_GOSE_3m_72h_3m"

# Final subject-score CSV (matches the documented run command).
DEFAULT_SCORES = COMP_DIR / "composite_robustness_subject_scores.csv"
DEFAULT_OUTDIR = NORM / "figures" / "outcome_figure"

TARGET_ROI_SET = "allROI_per_metric"
TARGET_SCORE_TYPE = "weighted_mean_aligned_z"

# Only imaging time points eligible for the primary 3-month GOSE analysis.
TP_KEYS = ["72h", "3m"]
TP_LABELS = {"72h": "72 hours", "3m": "3 months\n(concurrent)"}
TP_LINESTYLES = {"72h": "-", "3m": "--"}

# Bootstrap settings for 95% CIs (stratified by outcome group).
N_BOOT = 5000
BOOT_SEED = 2028

# Metric order used in the revised figure.
#METRICS = [("FD", "FD"), ("FA", "FA"), ("FWFA", "FW-FA")]
METRICS = [("FA", "FA"), ("FWFA", "FW-FA"), ("FD", "FD")]

# Okabe-Ito palette.
COLORS = {
    "FD": "#009E73",
    "FA": "#0072B2",
    "FWFA": "#E69F00",
}
OUTCOME_COLORS = {
    "incomplete": "#2B8CBE",
    "complete": "#4DBB9B",
}

# Final values reported in Table S7A. These are used only as an audit check;
# the plotted statistics are calculated from the participant-level score CSV.
EXPECTED_FINAL = {
    ("FD", "72h"): {"delta": 0.242, "auc": 0.621},
    ("FA", "72h"): {"delta": 0.259, "auc": 0.630},
    ("FWFA", "72h"): {"delta": 0.250, "auc": 0.625},
    ("FD", "3m"): {"delta": 0.309, "auc": 0.654},
    ("FA", "3m"): {"delta": 0.270, "auc": 0.635},
    ("FWFA", "3m"): {"delta": 0.256, "auc": 0.628},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the final 3-panel composite/3-month-GOSE figure."
    )
    parser.add_argument("--scores-csv", type=Path, default=DEFAULT_SCORES)
    parser.add_argument(
        "--dm-72h",
        type=Path,
        required=True,
        help="72-hour design matrix containing groups, subject_id, and 3-month GOSE_bin.",
    )
    parser.add_argument(
        "--dm-3m",
        type=Path,
        required=True,
        help="3-month design matrix containing groups, subject_id, and 3-month GOSE_bin.",
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--output-prefix",
        default="Figure4_composite_outcome_final",
    )
    parser.add_argument("--save-tiff", action="store_true")
    parser.add_argument("--tiff-dpi", type=int, default=600)
    parser.add_argument("--png-dpi", type=int, default=300)
    parser.add_argument("--fig-width", type=float, default=7.5)
    parser.add_argument("--fig-height", type=float, default=5.9)
    parser.add_argument(
        "--strict-final-values",
        action="store_true",
        help="Stop if calculated delta/AUC values do not match the final Table S7A values.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=N_BOOT,
        help="Stratified bootstrap resamples for AUC / Cliff's delta 95%% CIs.",
    )
    parser.add_argument(
        "--skip-final-value-check",
        action="store_true",
        help="Do not compare calculated values with the final Table S7A values.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Harmonisation helpers
# ---------------------------------------------------------------------------
def first_present(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    required: bool = True,
    label: str = "column",
) -> str | None:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    if required:
        raise ValueError(
            f"Could not find {label}. Tried {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None


def normalise_metric(value: object) -> str:
    text = str(value).strip().upper().replace("_", "-").replace(" ", "")
    if text in {"FWFA", "FW-FA"}:
        return "FWFA"
    if text in {"FA", "FD"}:
        return text
    return text.replace("-", "")


def normalise_timepoint(value: object) -> str:
    text = str(value).strip().lower().replace("_", "-")
    mapping = {
        "00-admission": "72h",
        "00admission": "72h",
        "baseline": "72h",
        "72-hours": "72h",
        "72hours": "72h",
        "72 h": "72h",
        "72h": "72h",
        "03-months": "3m",
        "03months": "3m",
        "3-months": "3m",
        "3months": "3m",
        "3 m": "3m",
        "3m": "3m",
        "12-months": "12m",
        "12months": "12m",
        "12 m": "12m",
        "12m": "12m",
    }
    return mapping.get(text, text)


def get_score_column(scores: pd.DataFrame) -> str:
    if TARGET_SCORE_TYPE in scores.columns:
        return TARGET_SCORE_TYPE

    candidates = [
        "score_value",
        "score",
        "composite_score",
        "value",
        "direction_aligned_composite",
    ]
    for candidate in candidates:
        if candidate in scores.columns:
            return candidate

    for column in scores.columns:
        if "aligned" in column.lower() and pd.api.types.is_numeric_dtype(scores[column]):
            return column

    raise ValueError(
        "Could not identify the direction-aligned composite score column. "
        f"Available columns: {list(scores.columns)}"
    )


def normalise_subject_id(series: pd.Series) -> pd.Series:
    """Normalise identifiers consistently across score and design-matrix files."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def require_columns(
    dataframe: pd.DataFrame,
    required: list[str],
    source: str,
) -> None:
    missing = sorted(set(required).difference(dataframe.columns))
    if missing:
        raise KeyError(f"{source} is missing required columns: {missing}")


OUTCOME_COLUMN_CANDIDATES = [
    "GOSE_bin",
    "GOSE_3m_bin",
    "GOSE_3months_bin",
    "GOSE3m_bin",
]
RAW_GOSE_COLUMN_CANDIDATES = [
    "GOSE_3months",
    "GOSE3months",
    "GOSE_3m",
    "GOSE3m",
    "GOSE",
]


def first_existing_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    for column in candidates:
        if column in dataframe.columns:
            return column
    lower_lookup = {str(column).lower(): column for column in dataframe.columns}
    for column in candidates:
        match = lower_lookup.get(column.lower())
        if match is not None:
            return match
    return None


def load_gose3_design_matrix(path: Path, label: str) -> pd.DataFrame:
    """
    Load the time-point-specific mTBI cohort and 3-month GOSE outcome.

    Controls are excluded using groups == -1, exactly as in the final
    3-month composite-association script.
    """
    if not path.exists():
        raise FileNotFoundError(f"{label} design matrix not found: {path}")

    design = pd.read_csv(path)
    require_columns(
        design,
        ["groups", "subject_id"],
        f"{label} design matrix ({path})",
    )

    outcome_column = first_existing_column(
        design,
        OUTCOME_COLUMN_CANDIDATES,
    )
    if outcome_column is None:
        raise KeyError(
            f"{label} design matrix ({path}) is missing a 3-month GOSE "
            f"binary column. Tried: {OUTCOME_COLUMN_CANDIDATES}"
        )

    design = design.copy()
    design["groups"] = pd.to_numeric(design["groups"], errors="coerce")
    design = design.loc[design["groups"].eq(-1)].copy()
    design["subject_id"] = normalise_subject_id(design["subject_id"])
    design["GOSE_3m_bin"] = pd.to_numeric(
        design[outcome_column],
        errors="coerce",
    )
    design = design.dropna(subset=["subject_id"])

    invalid = sorted(
        set(
            design.loc[
                design["GOSE_3m_bin"].notna(),
                "GOSE_3m_bin",
            ].unique()
        )
        - {0, 1}
    )
    if invalid:
        raise ValueError(
            f"{label}: 3-month GOSE binary outcome must contain only "
            f"0, 1, or missing; found {invalid}."
        )

    raw_column = first_existing_column(
        design,
        RAW_GOSE_COLUMN_CANDIDATES,
    )
    if raw_column is not None:
        raw = pd.to_numeric(design[raw_column], errors="coerce")
        observed = raw.notna() & design["GOSE_3m_bin"].notna()
        expected = np.where(raw.eq(8), 1.0, 0.0)
        mismatch = observed & ~np.isclose(
            design["GOSE_3m_bin"],
            expected,
            equal_nan=True,
        )
        if mismatch.any():
            examples = design.loc[
                mismatch,
                ["subject_id", raw_column, outcome_column],
            ].head(10)
            raise ValueError(
                f"{label}: inconsistent 3-month GOSE coding. Examples:\n"
                f"{examples.to_string(index=False)}"
            )

    outcome_nunique = (
        design.dropna(subset=["GOSE_3m_bin"])
        .groupby("subject_id")["GOSE_3m_bin"]
        .nunique()
    )
    conflicts = outcome_nunique[outcome_nunique > 1]
    if not conflicts.empty:
        raise ValueError(
            f"{label}: conflicting 3-month GOSE values for "
            f"{len(conflicts)} participants. Examples: "
            f"{conflicts.index[:10].tolist()}"
        )

    duplicated = design["subject_id"].duplicated(keep=False)
    if duplicated.any():
        duplicate_ids = (
            design.loc[duplicated, "subject_id"]
            .drop_duplicates()
            .head(10)
            .tolist()
        )
        raise ValueError(
            f"{label}: duplicate mTBI participant rows were found. "
            f"Examples: {duplicate_ids}"
        )

    return design[["subject_id", "GOSE_3m_bin"]].copy()


def validate_cross_matrix_outcomes(
    design_72h: pd.DataFrame,
    design_3m: pd.DataFrame,
) -> None:
    """Confirm that shared participants have identical 3-month GOSE coding."""
    shared = (
        design_72h.dropna(subset=["GOSE_3m_bin"])
        .merge(
            design_3m.dropna(subset=["GOSE_3m_bin"]),
            on="subject_id",
            how="inner",
            suffixes=("_72h", "_3m"),
            validate="one_to_one",
        )
    )
    mismatch = ~np.isclose(
        shared["GOSE_3m_bin_72h"],
        shared["GOSE_3m_bin_3m"],
    )
    if mismatch.any():
        raise ValueError(
            "3-month GOSE disagrees between the 72-hour and 3-month "
            "design matrices for: "
            f"{shared.loc[mismatch, 'subject_id'].head(10).tolist()}"
        )


def load_and_harmonise(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, str, str]:
    """
    Load composites, then attach outcome from the matching design matrix.

    The score CSV contains controls as well as participants with mTBI. It must
    not be used as the definitive GOSE source because controls can carry a
    placeholder GOSE_bin value. The design matrices define the eligible mTBI
    cohort at each imaging time point.
    """
    if not args.scores_csv.exists():
        raise FileNotFoundError(f"Score CSV not found: {args.scores_csv}")

    print(f"[info] loading scores: {args.scores_csv}")
    scores = pd.read_csv(args.scores_csv)

    metric_col = first_present(
        scores,
        ["metric", "Metric"],
        label="metric column",
    )
    tp_col = first_present(
        scores,
        ["timepoint_label", "timepoint", "tp", "imaging_timepoint"],
        label="time-point column",
    )
    participant_col = first_present(
        scores,
        ["subject_id", "idnr", "id", "participant_id", "participant"],
        label="participant ID in scores",
    )

    scores["metric_norm"] = scores[metric_col].map(normalise_metric)
    scores["tp_norm"] = scores[tp_col].map(normalise_timepoint)
    scores["subject_id_norm"] = normalise_subject_id(scores[participant_col])

    if "score_type" in scores.columns:
        available = scores["score_type"].dropna().unique().tolist()
        print(f"[info] score types available: {available}")
        if TARGET_SCORE_TYPE not in available:
            raise ValueError(
                f"Required score_type '{TARGET_SCORE_TYPE}' not found."
            )
        scores = scores.loc[
            scores["score_type"].eq(TARGET_SCORE_TYPE)
        ].copy()

    if "roi_set" in scores.columns:
        available = scores["roi_set"].dropna().unique().tolist()
        print(f"[info] ROI sets available: {available}")
        if TARGET_ROI_SET not in available:
            raise ValueError(
                f"Required roi_set '{TARGET_ROI_SET}' not found."
            )
        scores = scores.loc[
            scores["roi_set"].eq(TARGET_ROI_SET)
        ].copy()

    scores = scores.loc[
        scores["metric_norm"].isin([metric for metric, _ in METRICS])
        & scores["tp_norm"].isin(TP_KEYS)
    ].copy()

    if scores.empty:
        raise ValueError(
            "No eligible FD/FA/FW-FA rows at 72 hours or 3 months "
            "remained after filtering."
        )

    score_col = get_score_column(scores)
    scores[score_col] = pd.to_numeric(
        scores[score_col],
        errors="coerce",
    )

    duplicate_mask = scores.duplicated(
        subset=["subject_id_norm", "metric_norm", "tp_norm"],
        keep=False,
    )
    if duplicate_mask.any():
        duplicate_preview = scores.loc[
            duplicate_mask,
            ["subject_id_norm", "metric_norm", "tp_norm"],
        ].head(10)
        raise ValueError(
            "Duplicate participant × metric × time-point rows remain "
            f"after filtering. Example:\n{duplicate_preview.to_string(index=False)}"
        )

    print(f"[info] loading 72-hour design matrix: {args.dm_72h}")
    print(f"[info] loading 3-month design matrix: {args.dm_3m}")
    design_72h = load_gose3_design_matrix(args.dm_72h, "72 hours")
    design_3m = load_gose3_design_matrix(args.dm_3m, "3 months")
    validate_cross_matrix_outcomes(design_72h, design_3m)

    design_map = {
        "72h": design_72h,
        "3m": design_3m,
    }

    merged_parts: list[pd.DataFrame] = []
    for tp in TP_KEYS:
        part = scores.loc[scores["tp_norm"].eq(tp)].copy()
        part = part.merge(
            design_map[tp],
            left_on="subject_id_norm",
            right_on="subject_id",
            how="inner",
            validate="many_to_one",
        )
        part = part.dropna(subset=[score_col, "GOSE_3m_bin"]).copy()
        # Plot/statistics code uses 1 for incomplete recovery.
        part["poor_outcome"] = (
            1 - part["GOSE_3m_bin"].astype(int)
        ).astype(int)
        merged_parts.append(part)

        n_poor = int(part.loc[
            part["metric_norm"].eq("FD"),
            "poor_outcome",
        ].eq(1).sum())
        n_complete = int(part.loc[
            part["metric_norm"].eq("FD"),
            "poor_outcome",
        ].eq(0).sum())
        print(
            f"[cohort] {TP_LABELS[tp]}: "
            f"GOSE 8={n_complete}, GOSE <=7={n_poor} "
            "(mTBI only; FD rows used for the count)"
        )

    merged = pd.concat(merged_parts, ignore_index=True)
    if merged.empty:
        raise ValueError(
            "No mTBI score rows matched the supplied design matrices."
        )

    # The figure reports one n per time point, so every metric must use the
    # same participants and outcome split at that time point.
    for tp in TP_KEYS:
        at_tp = merged.loc[merged["tp_norm"].eq(tp)]
        counts = at_tp.groupby("metric_norm")["poor_outcome"].agg(
            n="size", n_gose_le7="sum"
        )
        missing_metrics = sorted(
            {metric for metric, _ in METRICS}.difference(counts.index)
        )
        if missing_metrics or counts.nunique().gt(1).any():
            raise ValueError(
                f"Participant counts differ across metrics at {TP_LABELS[tp]} "
                f"(missing metrics: {missing_metrics}):\n{counts}"
            )
        ids = at_tp.groupby("metric_norm")["subject_id_norm"].apply(frozenset)
        if ids.nunique() != 1:
            raise ValueError(
                f"Different participants contribute to different metrics at {TP_LABELS[tp]}."
            )

    return merged, score_col, "subject_id_norm"
# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full_like(p_values, np.nan, dtype=float)
    valid = np.isfinite(p_values)
    if not valid.any():
        return q_values

    p = p_values[valid]
    order = np.argsort(p)
    ranked = p[order]
    n = len(ranked)

    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    q_values[valid] = restored
    return q_values


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> tuple[float, float]:
    """Percentile 95% CI for AUC, resampling within each outcome group.

    Stratification keeps both group sizes fixed. Cliff's delta = 2*AUC - 1,
    so the same resamples give its interval.
    """
    rng = np.random.default_rng(seed)
    positive = y_score[y_true == 1]
    negative = y_score[y_true == 0]
    labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    boot = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        boot[index] = roc_auc_score(
            labels,
            np.r_[
                rng.choice(positive, len(positive), replace=True),
                rng.choice(negative, len(negative), replace=True),
            ],
        )
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(low), float(high)


def calculate_statistics(
    scores: pd.DataFrame,
    score_col: str,
    *,
    n_boot: int = N_BOOT,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []

    for tp in TP_KEYS:
        for metric, metric_label in METRICS:
            subset = scores.loc[
                scores["tp_norm"].eq(tp)
                & scores["metric_norm"].eq(metric),
                ["poor_outcome", score_col],
            ].dropna()

            poor = subset.loc[
                subset["poor_outcome"].astype(int).eq(1),
                score_col,
            ].astype(float).to_numpy()
            complete = subset.loc[
                subset["poor_outcome"].astype(int).eq(0),
                score_col,
            ].astype(float).to_numpy()

            if len(poor) == 0 or len(complete) == 0:
                raise ValueError(
                    f"Both GOSE groups are required for {metric_label} at {TP_LABELS[tp]}."
                )

            y_true = subset["poor_outcome"].astype(int).to_numpy()
            y_score = subset[score_col].astype(float).to_numpy()
            auc_value = roc_auc_score(y_true, y_score)
            auc_low, auc_high = bootstrap_auc_ci(
                y_true,
                y_score,
                n_boot=n_boot,
                seed=BOOT_SEED,
            )

            # For a continuous score with standard tie handling,
            # Cliff's delta = 2*AUC - 1 when the positive class is GOSE <=7.
            delta = 2.0 * auc_value - 1.0
            u_test = mannwhitneyu(
                poor,
                complete,
                alternative="two-sided",
                method="auto",
            )

            records.append(
                {
                    "timepoint": tp,
                    "timepoint_label": TP_LABELS[tp],
                    "metric": metric,
                    "metric_label": metric_label,
                    "n_gose_le7": len(poor),
                    "n_gose_8": len(complete),
                    "cliffs_delta": delta,
                    "delta_ci_low": 2.0 * auc_low - 1.0,
                    "delta_ci_high": 2.0 * auc_high - 1.0,
                    "auc": auc_value,
                    "auc_ci_low": auc_low,
                    "auc_ci_high": auc_high,
                    "p": float(u_test.pvalue),
                }
            )

    stats = pd.DataFrame.from_records(records)
    stats["q"] = bh_fdr(stats["p"].to_numpy())

    # Ensure deterministic panel ordering.
    metric_order = {metric: i for i, (metric, _) in enumerate(METRICS)}
    tp_order = {tp: i for i, tp in enumerate(TP_KEYS)}
    stats["__metric_order"] = stats["metric"].map(metric_order)
    stats["__tp_order"] = stats["timepoint"].map(tp_order)
    stats = (
        stats.sort_values(["__tp_order", "__metric_order"])
        .drop(columns=["__metric_order", "__tp_order"])
        .reset_index(drop=True)
    )
    return stats


def audit_final_values(
    stats: pd.DataFrame,
    *,
    strict: bool,
    skip: bool,
    tolerance: float = 0.0006,  # Table S7A values are reported to 3 decimals
) -> None:
    if skip:
        return

    mismatches: list[str] = []
    for row in stats.itertuples(index=False):
        expected = EXPECTED_FINAL[(row.metric, row.timepoint)]
        delta_diff = abs(row.cliffs_delta - expected["delta"])
        auc_diff = abs(row.auc - expected["auc"])
        if delta_diff > tolerance or auc_diff > tolerance:
            mismatches.append(
                f"{row.metric_label} {row.timepoint_label}: "
                f"calculated delta={row.cliffs_delta:.3f}, AUC={row.auc:.3f}; "
                f"expected approximately delta={expected['delta']:.3f}, "
                f"AUC={expected['auc']:.3f}"
            )

    if mismatches:
        message = (
            "Calculated statistics do not match the final Table S7A values. "
            "This usually means that an older score CSV, a non-all-ROI score, "
            "or different GOSE coding was supplied:\n  - "
            + "\n  - ".join(mismatches)
        )
        if strict:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning)
    else:
        print("[check] calculated delta/AUC values agree with final Table S7A.")


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def draw_half_violin(
    ax: plt.Axes,
    values: np.ndarray,
    *,
    position: float,
    side: str,
    color: str,
    width: float = 0.80,
    alpha: float = 0.35, #was 0.92 before
) -> None:
    parts = ax.violinplot(
        [values],
        positions=[position],
        widths=width,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method="scott",
    )
    body = parts["bodies"][0]
    body.set_facecolor(color)
    body.set_edgecolor(color)
    body.set_alpha(alpha)

    vertices = body.get_paths()[0].vertices
    if side == "left":
        vertices[:, 0] = np.minimum(vertices[:, 0], position)
    elif side == "right":
        vertices[:, 0] = np.maximum(vertices[:, 0], position)
    else:
        raise ValueError("side must be 'left' or 'right'")


def add_q_bracket(
    ax: plt.Axes,
    *,
    x_center: float,
    y: float,
    height: float,
    q_value: float,
) -> None:
    if not np.isfinite(q_value) or q_value >= 0.05:
        return
    x0, x1 = x_center - 0.30, x_center + 0.30
    ax.plot(
        [x0, x0, x1, x1],
        [y, y + height, y + height, y],
        color="black",
        linewidth=0.9,
        clip_on=False,
    )
    ax.text(
        x_center,
        y + height,
        "★",
        ha="center",
        va="bottom",
        fontsize=6,
        fontweight="bold",
    )


def get_stat_row(
    stats: pd.DataFrame,
    metric: str,
    tp: str,
) -> pd.Series:
    match = stats.loc[
        stats["metric"].eq(metric)
        & stats["timepoint"].eq(tp)
    ]
    if len(match) != 1:
        raise ValueError(
            f"Expected one statistics row for {metric} {tp}; found {len(match)}."
        )
    return match.iloc[0]


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def create_figure(
    scores: pd.DataFrame,
    score_col: str,
    stats: pd.DataFrame,
    args: argparse.Namespace,
) -> plt.Figure:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(args.fig_width, args.fig_height))
    grid = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.25, 1.0],
        width_ratios=[0.85, 1.15],
        left=0.145,
        right=0.97,
        bottom=0.29,
        top=0.94,
        hspace=0.92,
        wspace=0.42,
    )

    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])

    # -----------------------------------------------------------------------
    # Panel A: split violins
    # -----------------------------------------------------------------------
    positions = {
    ("72h", "FA"): 0.0,
    ("72h", "FWFA"): 1.0,
    ("72h", "FD"): 2.0,
    ("3m", "FA"): 4.0,
    ("3m", "FWFA"): 5.0,
    ("3m", "FD"): 6.0,
}
    
    rng = np.random.default_rng(2028)

    y_values = scores.loc[
        scores["tp_norm"].isin(TP_KEYS)
        & scores["metric_norm"].isin([m[0] for m in METRICS]),
        score_col,
    ].dropna().astype(float)
    y_min = float(y_values.min())
    y_max = float(y_values.max())
    y_range = max(y_max - y_min, 1.0)
    bracket_height = 0.025 * y_range
    bracket_offset = 0.06 * y_range

    for tp in TP_KEYS:
        for metric, metric_label in METRICS:
            position = positions[(tp, metric)]
            subset = scores.loc[
                scores["tp_norm"].eq(tp)
                & scores["metric_norm"].eq(metric),
                ["poor_outcome", score_col],
            ].dropna()

            incomplete = subset.loc[
                subset["poor_outcome"].astype(int).eq(1),
                score_col,
            ].astype(float).to_numpy()
            complete = subset.loc[
                subset["poor_outcome"].astype(int).eq(0),
                score_col,
            ].astype(float).to_numpy()

            draw_half_violin(
                ax_a,
                incomplete,
                position=position,
                side="left",
                color=OUTCOME_COLORS["incomplete"],
            )
            draw_half_violin(
                ax_a,
                complete,
                position=position,
                side="right",
                color=OUTCOME_COLORS["complete"],
            )

            # Jittered participant points.
            incomplete_x = position - rng.uniform(0.03, 0.18, size=len(incomplete))
            complete_x = position + rng.uniform(0.03, 0.18, size=len(complete))
            ax_a.scatter(
                incomplete_x,
                incomplete,
                s=8,
                color=OUTCOME_COLORS["incomplete"],
                alpha=0.7, #was 0.36 before
                linewidths=0,
                zorder=3,
            )
            ax_a.scatter(
                complete_x,
                complete,
                s=8,
                color=OUTCOME_COLORS["complete"],
                alpha=0.7, #was 0.36 before
                linewidths=0,
                zorder=3,
            )

            # Group medians.
            ax_a.plot(
                [position - 0.24, position - 0.02],
                [np.median(incomplete)] * 2,
                color="white",
                linewidth=1.7,
                zorder=4,
            )
            ax_a.plot(
                [position + 0.02, position + 0.24],
                [np.median(complete)] * 2,
                color="white",
                linewidth=1.7,
                zorder=4,
            )

            stat_row = get_stat_row(stats, metric, tp)
            local_max = max(np.max(incomplete), np.max(complete))
            add_q_bracket(
                ax_a,
                x_center=position,
                y=local_max + bracket_offset,
                height=bracket_height,
                q_value=float(stat_row["q"]),
            )

    ax_a.axhline(0, color="grey", linestyle=":", linewidth=0.9)
    tick_positions = [positions[(tp, metric)] for tp in TP_KEYS for metric, _ in METRICS]
    tick_labels = [label for _tp in TP_KEYS for _metric, label in METRICS]
    ax_a.set_xticks(tick_positions)
    ax_a.set_xticklabels(tick_labels)
    ax_a.tick_params(axis="x", labelsize=9)


    for tick_label, (metric, _label) in zip(
        ax_a.get_xticklabels(),
        [item for _tp in TP_KEYS for item in METRICS],
    ):
        tick_label.set_color(COLORS[metric])
        tick_label.set_fontweight("bold")

    # Group headings sit below the metric tick labels, away from the stars.
    group_centres = {"72h": 1.0, "3m": 5.0}
    for tp, x_centre in group_centres.items():
        ax_a.text(
            x_centre, -0.23, TP_LABELS[tp].replace("\n", " "),
            ha="center", va="top", fontsize=8,
            transform=ax_a.get_xaxis_transform(), clip_on=False,
        )
        # n is identical across metrics (checked in load_and_harmonise).
        count_row = get_stat_row(stats, METRICS[0][0], tp)
        ax_a.text(
            x_centre, -0.33,
            f"GOSE ≤7 n={int(count_row['n_gose_le7'])}; "
            f"GOSE 8 n={int(count_row['n_gose_8'])}",
            ha="center", va="top", fontsize=7, color="0.25",
            transform=ax_a.get_xaxis_transform(), clip_on=False,
        )
    ax_a.set_xlim(-0.65, 6.65)
    ax_a.set_ylim(y_min - 0.09 * y_range, y_max + 0.20 * y_range)
    ax_a.set_ylabel(
        "Direction-aligned composite Z-score\n"
        "(higher = greater mTBI-aligned deviation)",
        fontsize=7.5, labelpad=2,
    )
    # Lower the long vertical label to keep its upper end within the PDF page.
    ax_a.yaxis.set_label_coords(-0.065, 0.35)
    ax_a.set_title(
        "(A) Composite distributions by metric, imaging time point, and GOSE outcome",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax_a.grid(True, axis="y", alpha=0.20, linestyle=":")

    outcome_legend = [
        Patch(
            facecolor=OUTCOME_COLORS["incomplete"],
            edgecolor="none",
            label="GOSE ≤7 : incomplete recovery",
        ),
        Patch(
            facecolor=OUTCOME_COLORS["complete"],
            edgecolor="none",
            label="GOSE 8 : complete recovery",
        ),
    ]
    ax_a.legend(
        handles=outcome_legend,
        #title="Outcome group",
        title_fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.43),
        ncol=2, fontsize=7.5, frameon=False,
    )

    # -----------------------------------------------------------------------
    # Panel B: Cliff's delta
    # -----------------------------------------------------------------------
    x = np.arange(len(TP_KEYS))
    bar_width = 0.24

    for metric_index, (metric, metric_label) in enumerate(METRICS):
        deltas: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        q_values: list[float] = []
        for tp in TP_KEYS:
            row = get_stat_row(stats, metric, tp)
            deltas.append(float(row["cliffs_delta"]))
            lows.append(float(row["delta_ci_low"]))
            highs.append(float(row["delta_ci_high"]))
            q_values.append(float(row["q"]))
        yerr = np.array(
            [np.subtract(deltas, lows), np.subtract(highs, deltas)]
        )

        bars = ax_b.bar(
            x + (metric_index - 1) * bar_width,
            deltas,
            width=bar_width,
            color=COLORS[metric],
            edgecolor="black",
            linewidth=0.55,
            label=metric_label,
            yerr=yerr,
            error_kw={"elinewidth": 0.8, "capsize": 2, "capthick": 0.8, "ecolor": "black"},
        )
        for bar, q_value, high in zip(bars, q_values, highs):
            if np.isfinite(q_value) and q_value < 0.05:
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2,
                    high + 0.012,
                    "★",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    fontweight="bold",
                )

    ax_b.axhline(0, color="black", linewidth=0.7)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([TP_LABELS[tp] for tp in TP_KEYS])
    ax_b.tick_params(axis="x", labelsize=8)
    ax_b.set_ylabel(r"Cliff’s $\delta$ (95% CI)")
    ax_b.set_ylim(
        min(0.0, float(stats["delta_ci_low"].min()) - 0.03),
        max(0.40, float(stats["delta_ci_high"].max()) + 0.07),
    )
    ax_b.set_title(
        "(B) Composite outcome effect size",
        #r"(B) Composite outcome effect size: Cliff's $\delta$",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    #ax_b.legend(title="Metric", frameon=False, loc="upper right")
    ax_b.legend(
    #title="Metric",
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.36),
    ncol=3, fontsize=7.5, title_fontsize=8,
    )
    ax_b.grid(True, axis="y", alpha=0.22, linestyle=":")

    # -----------------------------------------------------------------------
    # Panel C: descriptive ROC curves
    # -----------------------------------------------------------------------
    for metric, metric_label in METRICS:
        for tp in TP_KEYS:
            subset = scores.loc[
                scores["metric_norm"].eq(metric)
                & scores["tp_norm"].eq(tp),
                ["poor_outcome", score_col],
            ].dropna()

            y_true = subset["poor_outcome"].astype(int).to_numpy()
            y_score = subset[score_col].astype(float).to_numpy()
            fpr, tpr, _ = roc_curve(y_true, y_score)
            auc_value = roc_auc_score(y_true, y_score)
            stat_row = get_stat_row(stats, metric, tp)
            if not np.isclose(auc_value, float(stat_row["auc"])):
                raise ValueError(f"ROC AUC differs from statistics table for {metric} {tp}.")

            if auc_value < 0.5:
                warnings.warn(
                    f"AUC below 0.5 for {metric_label} at {TP_LABELS[tp]}. "
                    "The direction-aligned composite should not be automatically "
                    "flipped; check that the final score file and GOSE coding were used.",
                    RuntimeWarning,
                )

            ax_c.plot(
                fpr,
                tpr,
                color=COLORS[metric],
                linestyle=TP_LINESTYLES[tp],
                linewidth=2.0,
                label=(
                    f"{metric_label} {TP_LABELS[tp].replace(chr(10), ' ')}: AUC={auc_value:.3f} "
                    f"({float(stat_row['auc_ci_low']):.2f}–{float(stat_row['auc_ci_high']):.2f})"
                ),
            )

    ax_c.plot(
        [0, 1],
        [0, 1],
        color="grey",
        linestyle=":",
        linewidth=0.9,
    )
    ax_c.set_xlim(0, 1)
    ax_c.tick_params(axis="x", labelsize=8)
    ax_c.set_ylim(0, 1.02)
    ax_c.set_xlabel("False positive rate", labelpad=8)
    ax_c.set_ylabel("True positive rate")
    ax_c.set_title(
        "(C) Descriptive ROC curves",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax_c.grid(True, alpha=0.18, linestyle=":")
    ax_c.legend(
        #title="Metric and imaging time point",
        title_fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.40),
        ncol=1, fontsize=7.0, frameon=False,
    )

    return fig


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    scores, score_col, _participant_col = load_and_harmonise(args)
    print(f"[info] composite score column: {score_col}")

    stats = calculate_statistics(scores, score_col, n_boot=args.n_boot)
    print("\n[statistics]")
    print(
        stats[
            [
                "timepoint_label",
                "metric_label",
                "n_gose_8",
                "n_gose_le7",
                "cliffs_delta",
                "delta_ci_low",
                "delta_ci_high",
                "auc",
                "auc_ci_low",
                "auc_ci_high",
                "p",
                "q",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )

    audit_final_values(
        stats,
        strict=args.strict_final_values,
        skip=args.skip_final_value_check,
    )

    stats_csv = args.outdir / f"{args.output_prefix}_statistics.csv"
    stats.to_csv(stats_csv, index=False)
    print(f"[saved] statistics: {stats_csv}")

    fig = create_figure(scores, score_col, stats, args)

    pdf_path = args.outdir / f"{args.output_prefix}.pdf"
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    print(f"[saved] PDF: {pdf_path}")

    png_path = args.outdir / f"{args.output_prefix}.png"
    fig.savefig(
        png_path,
        dpi=args.png_dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    print(f"[saved] PNG: {png_path}")

    if args.save_tiff:
        tiff_path = args.outdir / f"{args.output_prefix}.tiff"
        fig.savefig(
            tiff_path,
            dpi=args.tiff_dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        print(f"[saved] TIFF: {tiff_path}")

    plt.close(fig)
    print("[done]")


if __name__ == "__main__":
    main()
