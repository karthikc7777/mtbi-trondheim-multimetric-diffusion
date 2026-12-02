#!/usr/bin/env python3
"""
Exploratory association between the FD weighted direction-aligned composite
and post-traumatic amnesia (PTA) category among participants with mTBI.

The default composite file is the revised subject-score file whose ROI weights
and direction signs were derived from the 72-hour and 3-month case-control
effects. Those fixed coefficients may be applied to FD measured at 72 hours,
3 months, and 12 months.

For each imaging time point, the script performs:
  1. Spearman correlation between ordinal PTA severity and FD composite.
  2. Kruskal-Wallis comparison of the FD composite across PTA categories.
  3. HC3-robust adjusted OLS:
         FD composite ~ ordinal PTA + age + age^2 + sex + MR update.

PTA is an injury characteristic, so the script stops if PTA differs between the
72-hour, 3-month and 12-month clinical matrices for any participant.
PTA category colours are fixed per category across panels.
Adjusted OLS uses HC3 standard errors with t-based inference.

BH-FDR is applied separately across the three planned time-point tests for
Spearman, Kruskal-Wallis, and adjusted OLS. Pairwise Mann-Whitney comparisons
are exploratory and receive both overall and within-time-point BH correction.

Outputs
-------
FD_PTA_analysis_dataset.csv
FD_PTA_association_summary.csv
FD_PTA_adjusted_OLS_summary.csv
FD_PTA_pairwise_MannWhitney.csv
FD_PTA_sample_size_audit.csv
FD_PTA_boxplots.png / .pdf / .svg
FD_PTA_boxplots.tiff  (with --save-tiff)

Paths are read from the MTBI_ROOT environment variable (see config/paths.example.sh).
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests


ROOT = Path(os.environ.get("MTBI_ROOT", "."))
NORM = ROOT / "normative_modelling_baseline_forward_crosssectional_MRupdate"

DEFAULT_SCORES_CSV = (
    NORM
    / "secondary_composite_GOSE_3m_72h_3m"
    / "composite_robustness_subject_scores.csv"
)
DEFAULT_CLINICAL_CSV = (
    ROOT
    / "00-admission"
    / "template_space"
    / "fod_template"
    / "design_matrix_00admission_modelarray_excluded_FA_v2_clinical_GCS_mapped.csv"
)
DEFAULT_CLINICAL_3M_CSV = (
    ROOT / "03-months/template_space/fod_template/"
    "design_matrix_03months_modelarray_excluded_FD_v2_clinical.csv"
)
DEFAULT_CLINICAL_12M_CSV = (
    ROOT / "12-months/template_space/fod_template/"
    "design_matrix_12months_modelarray_excluded_FD_v2_clinical.csv"
)
DEFAULT_OUTDIR = NORM / "exploratory_FD_PTA_association_72h_3m_weights"

TIMEPOINT_ORDER = ["72h", "3m", "12m"]
TIMEPOINT_LABEL = {"72h": "72 hours", "3m": "3 months", "12m": "12 months"}
PLANNED_TIMEPOINT_FAMILY = len(TIMEPOINT_ORDER)


TIMEPOINT_ALIASES = {
    "00-admission": "72h",
    "00admission": "72h",
    "00_admission": "72h",
    "admission": "72h",
    "baseline": "72h",
    "72-hours": "72h",
    "72hours": "72h",
    "72 hours": "72h",
    "72 h": "72h",
    "72h": "72h",
    "03-months": "3m",
    "03months": "3m",
    "03_months": "3m",
    "3-months": "3m",
    "3months": "3m",
    "3 months": "3m",
    "3 m": "3m",
    "3m": "3m",
    "12-months": "12m",
    "12months": "12m",
    "12_months": "12m",
    "12 months": "12m",
    "12 m": "12m",
    "12m": "12m",
}

UNKNOWN_TEXT_PATTERN = re.compile(
    r"^(unknown|unwitnessed|missing|not\s*known|unavailable|n/?a|na|none\s*recorded)$",
    flags=re.IGNORECASE,
)

# Canonical order used only when PTA is stored as text and --pta-order is absent.
KNOWN_TEXT_PTA_ORDER = [
    ("No PTA", {"none", "no", "0", "no pta"}),
    ("<1 h", {"<1h", "< 1h", "0-1h", "0–1h", "less than 1h", "less than 1 hour"}),
    ("1–24 h", {"1-24h", "1–24h", "1 to 24h", "1-24 hours", "1–24 hours"}),
    (">24 h", {">24h", "> 24h", "24h+", "24 hours+", "more than 24h", "more than 24 hours"}),
]


class InputError(ValueError):
    """Raised when an input file is present but unsuitable for the analysis."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test associations between revised FD composites and PTA."
    )
    parser.add_argument(
        "--scores-csv",
        type=Path,
        default=DEFAULT_SCORES_CSV,
        help="Revised composite_robustness_subject_scores.csv.",
    )
    parser.add_argument(
        "--clinical-csv",
        type=Path,
        default=DEFAULT_CLINICAL_CSV,
        help="Clinical CSV containing PTA_cat and adjustment covariates.",
    )
    parser.add_argument("--clinical-3m-csv", type=Path, default=DEFAULT_CLINICAL_3M_CSV,
                        help="3-month FD clinical imaging matrix.")
    parser.add_argument("--clinical-12m-csv", type=Path, default=DEFAULT_CLINICAL_12M_CSV,
                        help="12-month FD clinical imaging matrix.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--metric", default="FD")
    parser.add_argument("--roi-set", default="allROI_per_metric")
    parser.add_argument("--score-type", default="weighted_mean_aligned_z")
    parser.add_argument("--pta-col", default="PTA_cat")
    parser.add_argument("--subject-col", default="subject_id")
    parser.add_argument(
        "--pta-exclude-values",
        default="",
        help=(
            "Comma-separated exact PTA values to exclude, for example '9,99'. "
            "Text labels such as unknown/unwitnessed are excluded automatically."
        ),
    )
    parser.add_argument(
        "--pta-order",
        default="",
        help=(
            "Optional comma-separated order for textual PTA categories. "
            "Example: 'No PTA,<1 h,1–24 h,>24 h'."
        ),
    )
    parser.add_argument("--save-tiff", action="store_true")
    parser.add_argument("--tiff-dpi", type=int, default=600)
    parser.add_argument("--png-dpi", type=int, default=300)
    parser.add_argument("--fig-width", type=float, default=7.5)
    parser.add_argument("--fig-height", type=float, default=3.7)
    parser.add_argument(
        "--pta-code-labels", default="1:<1 h,2:1–24 h",
        help=("Comma-separated numeric PTA code:display label pairs. "
              "Default: 1=<1 h and 2=1–24 h (Trondheim mTBI cohort coding). "
              "For example: '1:<1 h,2:1–24 h'.")
    )
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def require_columns(dataframe: pd.DataFrame, required: list[str], source: str) -> None:
    missing = sorted(set(required).difference(dataframe.columns))
    if missing:
        raise InputError(f"{source} is missing required columns: {missing}")


def find_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
    label: str,
) -> str:
    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate
    raise InputError(
        f"Could not identify {label}. Tried {candidates}. "
        f"Available columns: {list(dataframe.columns)}"
    )


def clean_subject_id(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def normalise_timepoint(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    return TIMEPOINT_ALIASES.get(text, str(value).strip())


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def apply_planned_bh(p_values: pd.Series, family_size: int) -> np.ndarray:
    """BH adjustment retaining the prespecified family size when rows are missing."""
    values = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return adjusted

    observed = values[valid]
    order = np.argsort(observed)
    ranked = observed[order] * family_size / np.arange(1, len(observed) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)

    restored = np.empty_like(ranked)
    restored[order] = ranked
    adjusted[valid] = restored
    return adjusted


def load_scores(args: argparse.Namespace) -> pd.DataFrame:
    require_file(args.scores_csv, "Composite scores CSV")
    scores = pd.read_csv(args.scores_csv)

    subject_column = find_column(
        scores,
        [args.subject_col, "subject_id", "idnr", "id", "participant_id"],
        "subject ID in the scores CSV",
    )
    timepoint_column = find_column(
        scores,
        ["timepoint", "timepoint_label", "tp"],
        "time point in the scores CSV",
    )
    metric_column = find_column(scores, ["metric", "Metric"], "metric")

    require_columns(scores, ["roi_set"], str(args.scores_csv))
    if args.score_type not in scores.columns:
        raise InputError(
            f"Score column {args.score_type!r} was not found in {args.scores_csv}. "
            f"Available columns: {list(scores.columns)}"
        )

    scores = scores.copy()
    scores["_subject_id"] = clean_subject_id(scores[subject_column])
    scores["_tp"] = scores[timepoint_column].map(normalise_timepoint)
    scores["_metric"] = scores[metric_column].astype("string").str.strip().str.upper()
    scores["_fd_score"] = pd.to_numeric(scores[args.score_type], errors="coerce")

    available_roi_sets = sorted(scores["roi_set"].dropna().astype(str).unique())
    if args.roi_set not in available_roi_sets:
        raise InputError(
            f"Requested ROI set {args.roi_set!r} was not found. "
            f"Available ROI sets: {available_roi_sets}"
        )

    selected = scores.loc[
        scores["_metric"].eq(str(args.metric).strip().upper())
        & scores["roi_set"].astype(str).eq(args.roi_set)
        & scores["_tp"].isin(TIMEPOINT_ORDER),
        ["_subject_id", "_tp", "_fd_score"],
    ].copy()

    selected = selected.dropna(subset=["_subject_id"])
    duplicated = selected.duplicated(["_subject_id", "_tp"], keep=False)
    if duplicated.any():
        examples = (
            selected.loc[duplicated, ["_subject_id", "_tp"]]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise InputError(
            "Composite rows are not unique by participant and time point. "
            f"Examples: {examples}"
        )

    if selected.empty:
        raise InputError(
            f"No rows remained for metric={args.metric!r}, "
            f"roi_set={args.roi_set!r}, and the three expected time points."
        )

    observed_timepoints = sorted(selected["_tp"].dropna().unique())
    missing_timepoints = [tp for tp in TIMEPOINT_ORDER if tp not in observed_timepoints]
    if missing_timepoints:
        raise InputError(
            "The revised score file is missing expected FD time points: "
            f"{missing_timepoints}. Observed: {observed_timepoints}"
        )

    print(f"[info] Loaded revised scores: {args.scores_csv}")
    print(f"[info] Metric={args.metric}; ROI set={args.roi_set}; score={args.score_type}")
    print(f"[info] Score rows retained: {len(selected)}")
    return selected


def choose_covariate_column(
    clinical: pd.DataFrame,
    candidates: list[str],
    label: str,
) -> str:
    for candidate in candidates:
        if candidate in clinical.columns:
            return candidate
    raise InputError(
        f"Clinical CSV is missing the required {label}. Tried {candidates}."
    )


def load_clinical_visit(args: argparse.Namespace, path: Path, timepoint: str) -> pd.DataFrame:
    require_file(path, f"{timepoint} clinical CSV")
    clinical = pd.read_csv(path)

    subject_column = find_column(
        clinical,
        [args.subject_col, "subject_id", "idnr", "id", "participant_id"],
        "subject ID in the clinical CSV",
    )
    require_columns(clinical, ["groups", args.pta_col], str(path))

    age_column = choose_covariate_column(
        clinical, ["age_model_z", "age_z"], "standardised age covariate"
    )
    age2_column = choose_covariate_column(
        clinical, ["age2_model_z", "age2_z"], "quadratic age covariate"
    )
    sex_column = choose_covariate_column(
        clinical, ["sex_binary"], "sex covariate"
    )
    mr_column = choose_covariate_column(
        clinical, ["MR_update", "MR_updateFO"], "MR-update covariate"
    )

    clinical = clinical.copy()
    clinical["_subject_id"] = clean_subject_id(clinical[subject_column])
    clinical["groups"] = pd.to_numeric(clinical["groups"], errors="coerce")

    invalid_groups = sorted(
        set(clinical.loc[clinical["groups"].notna(), "groups"].unique())
        - {-1, 1}
    )
    if invalid_groups:
        raise InputError(
            "The clinical groups column must use -1=mTBI and 1=control; "
            f"found {invalid_groups}."
        )

    clinical = clinical.loc[clinical["groups"].eq(-1)].copy()
    duplicated = clinical["_subject_id"].duplicated(keep=False)
    if duplicated.any():
        examples = clinical.loc[duplicated, "_subject_id"].head(10).tolist()
        raise InputError(
            "The clinical CSV contains duplicate mTBI participant rows. "
            f"Examples: {examples}"
        )

    output = clinical[
        [
            "_subject_id",
            args.pta_col,
            age_column,
            age2_column,
            sex_column,
            mr_column,
        ]
    ].copy()
    output.rename(
        columns={
            args.pta_col: "_pta_raw",
            age_column: "_age_z",
            age2_column: "_age2_z",
            sex_column: "_sex_binary",
            mr_column: "_mr_update",
        },
        inplace=True,
    )

    for column in ["_age_z", "_age2_z", "_sex_binary", "_mr_update"]:
        output[column] = pd.to_numeric(output[column], errors="coerce")

    output["_tp"] = timepoint
    print(f"[info] {timepoint} clinical file: {path}")
    print(f"[info] {timepoint} mTBI clinical rows: {len(output)}")
    return output


def load_clinical(args: argparse.Namespace) -> pd.DataFrame:
    frames = [
        load_clinical_visit(args, args.clinical_csv, "72h"),
        load_clinical_visit(args, args.clinical_3m_csv, "3m"),
        load_clinical_visit(args, args.clinical_12m_csv, "12m"),
    ]
    clinical = pd.concat(frames, ignore_index=True)
    if clinical.duplicated(["_subject_id", "_tp"]).any():
        raise InputError("Duplicate subject/timepoint in clinical matrices")

    # PTA describes the injury, so it must be identical in every visit matrix.
    pta_text = (
        clinical["_pta_raw"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    wide = (
        clinical.assign(_pta_check=pta_text)
        .pivot(index="_subject_id", columns="_tp", values="_pta_check")
    )
    conflicting = wide.apply(lambda row: row.dropna().nunique() > 1, axis=1)
    if conflicting.any():
        examples = wide.loc[conflicting].head(10)
        raise InputError(
            f"PTA differs across visit matrices for {int(conflicting.sum())} "
            f"participants. Examples:\n{examples.to_string()}"
        )
    print(
        f"[check] PTA consistent across visit matrices for "
        f"{int(wide.notna().sum(axis=1).gt(1).sum())} participants seen at >1 visit."
    )
    return clinical


def prepare_pta(
    series: pd.Series,
    exclude_values: list[str],
    explicit_order: list[str],
    numeric_labels: dict[float, str],
) -> tuple[pd.Series, pd.Series, list[str]]:
    raw = series.copy()
    text = raw.astype("string").str.strip()

    # Exclude missing and common unknown/unwitnessed textual categories.
    excluded = raw.isna() | text.str.match(UNKNOWN_TEXT_PATTERN, na=False)
    if exclude_values:
        excluded |= text.isin(exclude_values)

    cleaned_text = text.mask(excluded)
    numeric = pd.to_numeric(cleaned_text, errors="coerce")
    nonmissing_n = int(cleaned_text.notna().sum())
    numeric_n = int(numeric.notna().sum())

    if nonmissing_n == 0:
        raise InputError("No usable PTA values remained after exclusions.")

    # Numeric PTA_cat is treated as an ordered severity code.
    if numeric_n == nonmissing_n:
        codes = numeric.astype(float)
        values = sorted(codes.dropna().unique())
        missing_codes = [value for value in values if value not in numeric_labels]
        if missing_codes:
            raise InputError(
                "Unlabelled numeric PTA categories: " + str(missing_codes)
                + ". Supply verified --pta-code-labels, e.g. '1:<1 h,2:1–24 h'. "
                "Do not infer the clinical meaning from ordinal codes."
            )
        label_map = {value: numeric_labels[value] for value in values}
        if len(set(label_map.values())) != len(label_map):
            raise InputError("PTA code labels must be unique.")
        print("[PTA code labels — VERIFY against data dictionary]", label_map)
        labels = codes.map(label_map).astype("string")
        order = [label_map[value] for value in values]
        return labels, codes, order

    # Text categories: use an explicit order when supplied.
    if explicit_order:
        canonical = {label.strip().lower(): label.strip() for label in explicit_order}
        lower = cleaned_text.str.lower()
        unknown = sorted(set(lower.dropna().unique()) - set(canonical))
        if unknown:
            raise InputError(
                "Textual PTA values were not represented in --pta-order: "
                f"{unknown}"
            )
        code_map = {label.lower(): index for index, label in enumerate(explicit_order)}
        codes = lower.map(code_map).astype(float)
        labels = lower.map(canonical).astype("string")
        return labels, codes, explicit_order

    # Otherwise use the recognised four-level textual scheme.
    lower = cleaned_text.str.lower()
    alias_to_label: dict[str, str] = {}
    label_order: list[str] = []
    for display_label, aliases in KNOWN_TEXT_PTA_ORDER:
        label_order.append(display_label)
        for alias in aliases:
            alias_to_label[alias.lower()] = display_label

    labels = lower.map(alias_to_label).astype("string")
    unrecognised = sorted(lower.loc[cleaned_text.notna() & labels.isna()].unique())
    if unrecognised:
        raise InputError(
            "Unrecognised textual PTA categories: "
            f"{unrecognised}. Supply their order with --pta-order."
        )

    present_order = [label for label in label_order if labels.eq(label).any()]
    code_map = {label: index for index, label in enumerate(present_order)}
    codes = labels.map(code_map).astype(float)
    return labels, codes, present_order


def parse_pta_code_labels(arg: str) -> dict[float, str]:
    mapping: dict[float, str] = {}
    for item in parse_csv_list(arg):
        if ":" not in item:
            raise InputError(f"Invalid PTA code:label pair {item!r}")
        code, label = item.split(":", 1)
        try:
            numeric_code = float(code.strip())
        except ValueError as exc:
            raise InputError(f"Invalid PTA numeric code {code!r}") from exc
        if not label.strip() or numeric_code in mapping:
            raise InputError(f"Invalid or duplicated PTA label entry {item!r}")
        mapping[numeric_code] = label.strip()
    return mapping


def load_and_prepare(args: argparse.Namespace) -> pd.DataFrame:
    scores = load_scores(args)
    clinical = load_clinical(args)

    data = scores.merge(
        clinical,
        on=["_subject_id", "_tp"],
        how="inner",
        validate="one_to_one",
    )
    if data.empty:
        raise InputError("No participants matched between scores and clinical data.")

    exclude_values = parse_csv_list(args.pta_exclude_values)
    explicit_order = parse_csv_list(args.pta_order)
    labels, codes, order = prepare_pta(
        data["_pta_raw"],
        exclude_values=exclude_values,
        explicit_order=explicit_order,
        numeric_labels=parse_pta_code_labels(args.pta_code_labels),
    )
    data["_pta_label"] = labels
    data["_pta_code"] = codes

    # Participant-flow audit: counts are time-point-specific complete FD/PTA
    # cases, not counts of everyone imaged at that visit. This documents the
    # source of exclusions without assuming a reason in the figure caption.
    audit_rows = []
    for tp in TIMEPOINT_ORDER:
        score_tp = scores.loc[scores["_tp"].eq(tp)]
        merged_tp = data.loc[data["_tp"].eq(tp)]
        valid_score = merged_tp["_fd_score"].notna()
        valid_pta = merged_tp["_pta_code"].notna()
        audit_rows.append({
            "timepoint": tp,
            "FD_score_rows_pre_merge": int(len(score_tp)),
            "matched_clinical_mTBI_rows": int(len(merged_tp)),
            "missing_FD_composite_among_matched": int((~valid_score).sum()),
            "missing_or_excluded_PTA_among_matched": int((~valid_pta).sum()),
            "complete_FD_and_PTA": int((valid_score & valid_pta).sum()),
            "score_rows_without_matched_mTBI_clinical": int(len(score_tp) - len(merged_tp)),
        })
    audit = pd.DataFrame(audit_rows)
    print("[sample-size audit] Counts from FD-score selection through clinical/PTA matching:")
    print(audit.to_string(index=False))
    audit.to_csv(args.outdir / "FD_PTA_sample_size_audit.csv", index=False)
    expected_mtbi = {"72h": 130, "3m": 112, "12m": 112}
    for row in audit.itertuples(index=False):
        target = expected_mtbi[row.timepoint]
        if row.complete_FD_and_PTA != target:
            print(f"[WARNING] {row.timepoint}: {row.complete_FD_and_PTA} complete FD/PTA rows "
                  f"versus {target} expected imaged mTBI; check missingness and codes.")

    data = data.dropna(
        subset=["_subject_id", "_tp", "_fd_score", "_pta_code"]
    ).copy()

    if data.empty:
        raise InputError("No complete FD/PTA rows remained for analysis.")

    print(f"[info] PTA order: {order}")
    if exclude_values:
        print(f"[info] User-excluded PTA values: {exclude_values}")
    print("[info] Analysis rows by time point and PTA category:")
    print(pd.crosstab(data["_tp"], data["_pta_label"]).to_string())
    return data


def cliffs_delta_group2_minus_group1(group1: np.ndarray, group2: np.ndarray) -> float:
    comparisons = group2[:, None] - group1[None, :]
    return float(
        (np.sum(comparisons > 0) - np.sum(comparisons < 0))
        / comparisons.size
    )


def run_unadjusted_statistics(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, object]] = []
    pairwise_rows: list[dict[str, object]] = []

    for timepoint in TIMEPOINT_ORDER:
        subset = data.loc[data["_tp"].eq(timepoint)].copy()
        subset = subset.dropna(subset=["_fd_score", "_pta_code"])
        n = len(subset)
        n_categories = int(subset["_pta_label"].nunique())

        rho = np.nan
        p_spearman = np.nan
        if n >= 4 and subset["_pta_code"].nunique() >= 2:
            rho, p_spearman = spearmanr(
                subset["_pta_code"],
                subset["_fd_score"],
                nan_policy="omit",
            )

        kruskal_h = np.nan
        p_kruskal = np.nan
        groups = [
            group["_fd_score"].to_numpy(dtype=float)
            for _, group in subset.groupby("_pta_label", sort=False)
            if len(group) >= 2
        ]
        if len(groups) >= 2:
            kruskal_h, p_kruskal = kruskal(*groups)

        summary_rows.append(
            {
                "timepoint": timepoint,
                "n": n,
                "n_pta_categories": n_categories,
                "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                "spearman_p": float(p_spearman) if np.isfinite(p_spearman) else np.nan,
                "kruskal_H": float(kruskal_h) if np.isfinite(kruskal_h) else np.nan,
                "kruskal_p": float(p_kruskal) if np.isfinite(p_kruskal) else np.nan,
                "FD_score_mean": float(subset["_fd_score"].mean()) if n else np.nan,
                "FD_score_sd": float(subset["_fd_score"].std(ddof=1)) if n > 1 else np.nan,
            }
        )

        categories = (
            subset[["_pta_label", "_pta_code"]]
            .drop_duplicates()
            .sort_values("_pta_code")["_pta_label"]
            .tolist()
        )
        for first_index, group1_label in enumerate(categories):
            for group2_label in categories[first_index + 1 :]:
                group1 = subset.loc[
                    subset["_pta_label"].eq(group1_label), "_fd_score"
                ].dropna()
                group2 = subset.loc[
                    subset["_pta_label"].eq(group2_label), "_fd_score"
                ].dropna()
                if len(group1) < 2 or len(group2) < 2:
                    continue

                statistic, p_value = mannwhitneyu(
                    group1,
                    group2,
                    alternative="two-sided",
                    method="auto",
                )
                values1 = group1.to_numpy(dtype=float)
                values2 = group2.to_numpy(dtype=float)
                pairwise_rows.append(
                    {
                        "timepoint": timepoint,
                        "pta_group_1": group1_label,
                        "pta_group_2": group2_label,
                        "n_1": len(values1),
                        "n_2": len(values2),
                        "mean_1": float(values1.mean()),
                        "mean_2": float(values2.mean()),
                        "mannwhitney_U_group1": float(statistic),
                        "p": float(p_value),
                        "cliffs_delta_group2_minus_group1": cliffs_delta_group2_minus_group1(
                            values1, values2
                        ),
                    }
                )

    summary = pd.DataFrame(summary_rows)
    summary["spearman_q_BH_3timepoints"] = apply_planned_bh(
        summary["spearman_p"], PLANNED_TIMEPOINT_FAMILY
    )
    summary["kruskal_q_BH_3timepoints"] = apply_planned_bh(
        summary["kruskal_p"], PLANNED_TIMEPOINT_FAMILY
    )

    pairwise = pd.DataFrame(pairwise_rows)
    if not pairwise.empty:
        pairwise["q_BH_all_pairwise"] = multipletests(
            pairwise["p"].to_numpy(dtype=float), method="fdr_bh"
        )[1]
        pairwise["q_BH_within_timepoint"] = np.nan
        for _, indices in pairwise.groupby("timepoint").groups.items():
            pairwise.loc[indices, "q_BH_within_timepoint"] = multipletests(
                pairwise.loc[indices, "p"].to_numpy(dtype=float),
                method="fdr_bh",
            )[1]

    return summary, pairwise


def run_adjusted_ols(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    model_columns = [
        "_fd_score",
        "_pta_code",
        "_age_z",
        "_age2_z",
        "_sex_binary",
        "_mr_update",
    ]
    formula = (
        "_fd_score ~ _pta_code + _age_z + _age2_z "
        "+ _sex_binary + _mr_update"
    )

    for timepoint in TIMEPOINT_ORDER:
        subset = data.loc[data["_tp"].eq(timepoint)].copy()
        subset = subset.dropna(subset=model_columns)

        row: dict[str, object] = {
            "timepoint": timepoint,
            "n": len(subset),
            "formula": formula,
            "pta_beta": np.nan,
            "pta_se_HC3": np.nan,
            "pta_t_HC3": np.nan,
            "pta_p_HC3": np.nan,
            "model_R2": np.nan,
            "estimable": False,
            "error": "",
        }

        if len(subset) < 12:
            row["error"] = "Fewer than 12 complete observations"
            rows.append(row)
            continue
        if subset["_pta_code"].nunique() < 2:
            row["error"] = "Fewer than two PTA categories"
            rows.append(row)
            continue

        try:
            fit = ols(formula, data=subset).fit(cov_type="HC3", use_t=True)
            row.update(
                {
                    "n": int(fit.nobs),
                    "pta_beta": float(fit.params.get("_pta_code", np.nan)),
                    "pta_se_HC3": float(fit.bse.get("_pta_code", np.nan)),
                    "pta_t_HC3": float(fit.tvalues.get("_pta_code", np.nan)),
                    "pta_p_HC3": float(fit.pvalues.get("_pta_code", np.nan)),
                    "model_R2": float(fit.rsquared),
                    "estimable": True,
                }
            )
        except Exception as error:  # noqa: BLE001 - preserve model failure in output
            row["error"] = str(error)
        rows.append(row)

    results = pd.DataFrame(rows)
    results["pta_q_BH_3timepoints"] = apply_planned_bh(
        results["pta_p_HC3"], PLANNED_TIMEPOINT_FAMILY
    )
    return results


def plot_fd_by_pta(
    data: pd.DataFrame,
    summary: pd.DataFrame,
    outdir: Path,
    args: argparse.Namespace,
) -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(args.fig_width, args.fig_height),
        sharey=True,
        constrained_layout=False,
    )
    random_generator = np.random.default_rng(42)

    category_order = (
        data[["_pta_label", "_pta_code"]]
        .drop_duplicates()
        .sort_values("_pta_code")["_pta_label"]
        .tolist()
    )
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#999999", "#56B4E9"]
    # Colour is tied to the PTA category, so it is identical in every panel
    # even when a category is absent at one time point.
    category_colour = {
        label: palette[index % len(palette)]
        for index, label in enumerate(category_order)
    }

    panel_labels = ["(A)", "(B)", "(C)"]

    for axis, timepoint, panel_label in zip(axes, TIMEPOINT_ORDER, panel_labels):
        subset = data.loc[data["_tp"].eq(timepoint)].copy()
        box_data: list[np.ndarray] = []
        labels: list[str] = []

        for label in category_order:
            values = subset.loc[
                subset["_pta_label"].eq(label), "_fd_score"
            ].dropna().to_numpy(dtype=float)
            if len(values):
                box_data.append(values)
                labels.append(str(label))

        if not box_data:
            axis.text(0.5, 0.5, "No data", transform=axis.transAxes, ha="center", va="center")
            axis.set_axis_off()
            continue

        boxplot = axis.boxplot(
            box_data,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.2},
            boxprops={"linewidth": 1.0},
            whiskerprops={"linewidth": 1.0},
            capprops={"linewidth": 1.0},
        )
        for label, patch in zip(labels, boxplot["boxes"]):
            patch.set_facecolor(category_colour[label])
            patch.set_alpha(0.45)

        for index, values in enumerate(box_data, start=1):
            jitter = random_generator.normal(0, 0.045, size=len(values))
            axis.scatter(
                np.full(len(values), index) + jitter,
                values,
                s=18,
                color=category_colour[labels[index - 1]],
                edgecolor="black",
                linewidth=0.25,
                alpha=0.75,
                zorder=3,
            )

        axis.axhline(0, color="0.55", linestyle=":", linewidth=0.9)
        axis.set_xticks(np.arange(1, len(labels) + 1))
        axis.set_xticklabels(
            [f"{label}\n(n={len(values)})" for label, values in zip(labels, box_data)],
            rotation=0, ha="center", fontsize=7.3,
        )
        axis.set_title(TIMEPOINT_LABEL[timepoint], fontweight="bold", fontsize=10, pad=8)

        # Panel label: (A), (B), (C)
        axis.text(
            -0.06,
            1.01,
            panel_label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

        axis.grid(True, axis="y", alpha=0.20, linestyle=":")

        result = summary.loc[summary["timepoint"].eq(timepoint)]
        if not result.empty:
            row = result.iloc[0]
            rho_text = "NA" if pd.isna(row["spearman_rho"]) else f"{row['spearman_rho']:.2f}"
            q_s_text = (
                "NA" if pd.isna(row["spearman_q_BH_3timepoints"])
                else f"{row['spearman_q_BH_3timepoints']:.3f}"
            )
            q_kw_text = (
                "NA" if pd.isna(row["kruskal_q_BH_3timepoints"])
                else f"{row['kruskal_q_BH_3timepoints']:.3f}"
            )
            axis.text(
                0.50,
                -0.30,
                # Statistics below the x-axis, clear of plotted data.
                (
                  rf"ρ={rho_text}, $q$={q_s_text}"
                  "\n"
                  rf"KW $q$={q_kw_text}"
                ),
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=7.5,
                clip_on=False,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "0.8",
                    "alpha": 0.9,
                },
            )

    axes[0].set_ylabel("FD weighted direction-aligned composite", fontsize=9)
    if len(category_order) == 2:
        # With two PTA categories, Spearman's rho is a rank-biserial-type
        # association and Kruskal-Wallis is equivalent to Mann-Whitney U.
        print(
            "[note] Two PTA categories: describe as a two-category comparison, "
            "not a dose-response association."
        )

    # Fixed-size publication export (no bbox_inches='tight' enlargement).
    figure.subplots_adjust(left=0.115, right=0.985, bottom=0.32, top=0.84, wspace=0.25)
    png_path = outdir / "FD_PTA_boxplots.png"
    figure.savefig(png_path, dpi=args.png_dpi, facecolor="white")
    print(f"[saved] {png_path}")

    pdf_path = outdir / "FD_PTA_boxplots.pdf"
    figure.savefig(pdf_path, facecolor="white")
    print(f"[saved] {pdf_path}")

    # Direct SVG export (avoids edge artefacts from PDF-to-SVG conversion).
    svg_path = outdir / "FD_PTA_boxplots.svg"
    figure.savefig(svg_path, facecolor="white")
    print(f"[saved] {svg_path}")

    if args.save_tiff:
        from PIL import Image
        import io
        tiff_path = outdir / "FD_PTA_boxplots.tiff"
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=args.tiff_dpi, facecolor="white")
        buffer.seek(0)
        with Image.open(buffer) as image:
            image.convert("RGB").save(
                tiff_path, format="TIFF", compression="tiff_lzw",
                dpi=(args.tiff_dpi, args.tiff_dpi)
            )
        print(f"[saved] {tiff_path}")

    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("FD–PTA association using revised 72-hour/3-month-derived composites")
    print("=" * 72)
    print(f"[info] Scores CSV:   {args.scores_csv}")
    print(f"[info] Baseline clinical CSV: {args.clinical_csv}")
    print(f"[info] 3m clinical CSV: {args.clinical_3m_csv}")
    print(f"[info] 12m clinical CSV: {args.clinical_12m_csv}")
    print(f"[info] Output dir:   {args.outdir}")

    data = load_and_prepare(args)

    analysis_path = args.outdir / "FD_PTA_analysis_dataset.csv"
    data.to_csv(analysis_path, index=False)
    print(f"[saved] {analysis_path}")

    summary, pairwise = run_unadjusted_statistics(data)
    adjusted = run_adjusted_ols(data)

    summary_path = args.outdir / "FD_PTA_association_summary.csv"
    adjusted_path = args.outdir / "FD_PTA_adjusted_OLS_summary.csv"
    pairwise_path = args.outdir / "FD_PTA_pairwise_MannWhitney.csv"

    summary.to_csv(summary_path, index=False)
    adjusted.to_csv(adjusted_path, index=False)
    pairwise.to_csv(pairwise_path, index=False)

    for path in [summary_path, adjusted_path, pairwise_path]:
        print(f"[saved] {path}")

    print("\n=== FD–PTA ASSOCIATION SUMMARY ===")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    print("\n=== ADJUSTED OLS SUMMARY ===")
    print(adjusted.to_string(index=False, float_format=lambda value: f"{value:.6g}"))

    plot_fd_by_pta(data, summary, args.outdir, args)
    print("[DONE]")


if __name__ == "__main__":
    main()