#!/usr/bin/env python3
"""
Fully within-outer-fold nested-CV classification of 12-month GOSE.

For each outer fold, metric-specific composite weights and direction signs are
re-derived from case-control ROI-level normative Z-scores using only controls
and mTBI participants in the current outer-training fold. The outer-test mTBI
participants never contribute to feature construction, imputation, scaling,
hyperparameter selection, or model fitting.

The composite definition is based only on 72-hour and 3-month case-control
effects:

    d_rt = (mean_control - mean_outer-training-mTBI) / pooled_SD
    weight_r = mean_t(abs(d_rt)), t in {72 h, 3 m}
    direction_r = -sign(mean_t(d_rt)), t in {72 h, 3 m}

The same fold-specific coefficients are applied to imaging measured at 72 hours,
3 months, and 12 months. Thus, 72-hour and 3-month classifications are
prospective for 12-month GOSE, whereas 12-month classification is concurrent
and is reported descriptively.

Outcome coding:
    GOSE_12m_bin = 1: GOSE 8
    GOSE_12m_bin = 0: GOSE <= 7

Models for FD, FA, and FW-FA:
    Clinical
    Metric only
    Clinical + metric

Clinical predictors:
    age_z, age2_z, sex_binary, MR_update,
    PTA_cat, previousMTBI, GCS

Cross-validation:
    Five repeated outer five-fold stratified splits (25 outer folds), with
    logistic-regression C selected by inner stratified five-fold CV using
    ROC-AUC. Median imputation and standardisation are fitted on outer-training
    data only.

Multiplicity:
    Primary four-test FD family at 72 hours and 3 months.
    Secondary 12-test family across FD, FA, and FW-FA at 72 hours and 3 months.
    Twelve-month-imaging contrasts are concurrent/descriptive and excluded from
    both prospective families.

No locked-composite sensitivity analysis is included.

Comment-4 sensitivity (--acute-only-weights):
    72-hour composites use weights/signs from 72-hour case-control effects
    only. 3-month and 12-month composites are unchanged (72 h + 3 m effects),
    so their rows should reproduce the primary analysis exactly.
"""

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


OUTER_FOLDS = 5
INNER_FOLDS = 5
SEED_LIST = [42, 123, 456, 789, 1010]
C_GRID = np.logspace(-3, 2, 15)
DEFAULT_N_BOOT = 1000

METRIC_ORDER = ["FD", "FA", "FWFA"]
METRIC_LABEL = {"FD": "FD", "FA": "FA", "FWFA": "FW-FA"}
METRIC_COLOR = {"FD": "#009E73", "FA": "#0072B2", "FWFA": "#E69F00"}

CLINICAL_COLUMNS = [
    "age_z",
    "age2_z",
    "sex_binary",
    "MR_update",
    "PTA_cat",
    "previousMTBI",
    "GCS",
]

FEATURE_ORDER = ["CLINICAL", "METRIC_ONLY", "CLIN_PLUS_METRIC"]

TP_ORDER = ["00-admission", "03-months", "12-months"]
TP_LABEL = {
    "00-admission": "72 h",
    "03-months": "3 m",
    "12-months": "12 m",
}
TP_NOTE = {
    "00-admission": "prospective",
    "03-months": "prospective",
    "12-months": "concurrent",
}
PROSPECTIVE_TIMEPOINTS = ["00-admission", "03-months"]
DERIVATION_TIMEPOINTS = ["00-admission", "03-months"]

MODE_WITHIN = "within_fold_rederived_72h_3m"

CONTRASTS = [
    ("CLINICAL", "METRIC_ONLY"),
    ("CLINICAL", "CLIN_PLUS_METRIC"),
]


TIMEPOINT_ALIASES = {
    "00-admission": "00-admission",
    "00_admission": "00-admission",
    "admission": "00-admission",
    "baseline": "00-admission",
    "72h": "00-admission",
    "72 h": "00-admission",
    "72hours": "00-admission",
    "72 hours": "00-admission",
    "03-months": "03-months",
    "03_months": "03-months",
    "3m": "03-months",
    "3 m": "03-months",
    "3months": "03-months",
    "3 months": "03-months",
    "12-months": "12-months",
    "12_months": "12-months",
    "12m": "12-months",
    "12 m": "12-months",
    "12months": "12-months",
    "12 months": "12-months",
}

METRIC_ALIASES = {
    "FD": "FD",
    "FA": "FA",
    "FWFA": "FWFA",
    "FW-FA": "FWFA",
    "FW_FA": "FWFA",
    "FREEWATERFA": "FWFA",
    "FREE-WATER-FA": "FWFA",
}


ROI_COLUMN_ALIASES = ["roi", "ROI", "roi_name", "region", "region_name"]
Z_COLUMN_ALIASES = [
    "z_score",
    "zscore",
    "Z_score",
    "Z",
    "z",
    "normative_z",
    "normative_zscore",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roi-z-csv", type=Path, required=True)
    parser.add_argument("--dm-72h", type=Path, required=True)
    parser.add_argument("--dm-3m", type=Path, required=True)
    parser.add_argument("--dm-12m", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("."))
    parser.add_argument("--roi-col", default=None)
    parser.add_argument("--z-col", default=None)
    parser.add_argument(
        "--min-group-n-for-d",
        type=int,
        default=3,
        help="Minimum finite observations per group for an ROI-level Cohen d.",
    )
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--acute-only-weights",
        action="store_true",
        help="Derive 72-hour composite weights/signs from 72-hour effects only.",
    )
    parser.add_argument("--save-tiff", action="store_true")
    parser.add_argument("--tiff-dpi", type=int, default=600)
    return parser.parse_args()


def normalise_subject_id(series):
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def normalise_timepoint(value):
    if pd.isna(value):
        return pd.NA
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return TIMEPOINT_ALIASES.get(text, str(value).strip())


def normalise_metric(value):
    if pd.isna(value):
        return pd.NA
    text = str(value).strip().upper().replace(" ", "")
    return METRIC_ALIASES.get(text, text)


def require_columns(dataframe, required, source):
    missing = sorted(set(required).difference(dataframe.columns))
    if missing:
        raise KeyError(f"{source} is missing required columns: {missing}")


def select_column(dataframe, explicit, aliases, label, source):
    if explicit is not None:
        if explicit not in dataframe.columns:
            raise KeyError(
                f"{source}: requested {label} column {explicit!r} was not found."
            )
        return explicit
    for candidate in aliases:
        if candidate in dataframe.columns:
            return candidate
    raise KeyError(
        f"{source}: could not identify the {label} column. "
        f"Tried {aliases}; use the corresponding command-line option."
    )


def load_full_design_matrix(path, label):
    design = pd.read_csv(path)
    require_columns(
        design,
        ["groups", "subject_id", "GOSE_12m_bin"] + CLINICAL_COLUMNS,
        f"{label} design matrix ({path})",
    )

    design = design.copy()
    design["subject_id"] = normalise_subject_id(design["subject_id"])
    design["groups"] = pd.to_numeric(design["groups"], errors="coerce")
    design["GOSE_12m_bin"] = pd.to_numeric(
        design["GOSE_12m_bin"], errors="coerce"
    )

    invalid_groups = sorted(
        set(design.loc[design["groups"].notna(), "groups"].unique()) - {-1, 1}
    )
    if invalid_groups:
        raise ValueError(
            f"{label}: groups must use -1=mTBI and 1=control; "
            f"found {invalid_groups}."
        )

    invalid_outcomes = sorted(
        set(
            design.loc[
                design["GOSE_12m_bin"].notna(), "GOSE_12m_bin"
            ].unique()
        )
        - {0, 1}
    )
    if invalid_outcomes:
        raise ValueError(
            f"{label}: GOSE_12m_bin must contain only 0, 1, or missing; "
            f"found {invalid_outcomes}."
        )

    if "GOSE_12mnd" in design.columns:
        raw = pd.to_numeric(design["GOSE_12mnd"], errors="coerce")
        observed = raw.notna() & design["GOSE_12m_bin"].notna()
        expected = np.where(raw.eq(8), 1.0, 0.0)
        mismatch = observed & ~np.isclose(
            design["GOSE_12m_bin"], expected, equal_nan=True
        )
        if mismatch.any():
            examples = design.loc[
                mismatch,
                ["subject_id", "GOSE_12mnd", "GOSE_12m_bin"],
            ].head(10)
            raise ValueError(
                f"{label}: inconsistent 12-month GOSE coding. Examples:\n"
                f"{examples.to_string(index=False)}"
            )

    duplicated = design["subject_id"].duplicated(keep=False)
    if duplicated.any():
        examples = design.loc[duplicated, "subject_id"].head(10).tolist()
        raise ValueError(
            f"{label}: duplicate subject rows found. Examples: {examples}"
        )

    for column in CLINICAL_COLUMNS:
        design[column] = pd.to_numeric(design[column], errors="coerce")

    return design[
        ["subject_id", "groups", "GOSE_12m_bin"] + CLINICAL_COLUMNS
    ].copy()


def validate_cross_matrix_groups_and_outcomes(design_map):
    labels = list(design_map)
    for index, left_label in enumerate(labels):
        left = design_map[left_label][
            ["subject_id", "groups", "GOSE_12m_bin"]
        ]
        for right_label in labels[index + 1 :]:
            right = design_map[right_label][
                ["subject_id", "groups", "GOSE_12m_bin"]
            ]
            shared = left.merge(
                right,
                on="subject_id",
                how="inner",
                suffixes=("_left", "_right"),
                validate="one_to_one",
            )
            group_mismatch = shared["groups_left"] != shared["groups_right"]
            if group_mismatch.any():
                raise ValueError(
                    f"Group coding disagrees between {left_label} and "
                    f"{right_label} for subjects: "
                    f"{shared.loc[group_mismatch, 'subject_id'].head(10).tolist()}"
                )

            observed = (
                shared["GOSE_12m_bin_left"].notna()
                & shared["GOSE_12m_bin_right"].notna()
            )
            outcome_mismatch = observed & ~np.isclose(
                shared["GOSE_12m_bin_left"],
                shared["GOSE_12m_bin_right"],
            )
            if outcome_mismatch.any():
                raise ValueError(
                    f"GOSE_12m_bin disagrees between {left_label} and "
                    f"{right_label} for subjects: "
                    f"{shared.loc[outcome_mismatch, 'subject_id'].head(10).tolist()}"
                )


def load_roi_z(path, roi_col=None, z_col=None):
    roi_data = pd.read_csv(path)
    require_columns(
        roi_data,
        ["subject_id", "timepoint", "metric"],
        str(path),
    )
    roi_column = select_column(
        roi_data, roi_col, ROI_COLUMN_ALIASES, "ROI", str(path)
    )
    z_column = select_column(
        roi_data, z_col, Z_COLUMN_ALIASES, "Z-score", str(path)
    )

    roi_data = roi_data[
        ["subject_id", "timepoint", "metric", roi_column, z_column]
    ].copy()
    roi_data.rename(
        columns={roi_column: "roi", z_column: "z_score"}, inplace=True
    )
    roi_data["subject_id"] = normalise_subject_id(roi_data["subject_id"])
    roi_data["timepoint"] = roi_data["timepoint"].map(normalise_timepoint)
    roi_data["metric"] = roi_data["metric"].map(normalise_metric)
    roi_data["roi"] = roi_data["roi"].astype("string").str.strip()
    roi_data["z_score"] = pd.to_numeric(roi_data["z_score"], errors="coerce")

    roi_data = roi_data.loc[
        roi_data["timepoint"].isin(TP_ORDER)
        & roi_data["metric"].isin(METRIC_ORDER)
        & roi_data["subject_id"].notna()
        & roi_data["roi"].notna()
    ].copy()

    duplicated = roi_data.duplicated(
        ["subject_id", "timepoint", "metric", "roi"], keep=False
    )
    if duplicated.any():
        examples = (
            roi_data.loc[
                duplicated,
                ["subject_id", "timepoint", "metric", "roi"],
            ]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            "ROI Z-score rows are not unique by subject x timepoint x "
            f"metric x ROI. Examples: {examples}"
        )

    if roi_data.empty:
        raise ValueError("No eligible ROI-level Z-score rows remained.")

    return roi_data


def attach_group_labels(roi_data, design_map):
    group_rows = []
    for timepoint, design in design_map.items():
        temp = design[["subject_id", "groups"]].copy()
        temp["timepoint"] = timepoint
        group_rows.append(temp)
    groups = pd.concat(group_rows, ignore_index=True)

    merged = roi_data.merge(
        groups,
        on=["subject_id", "timepoint"],
        how="left",
        validate="many_to_one",
    )
    missing = merged["groups"].isna()
    if missing.any():
        examples = (
            merged.loc[missing, ["subject_id", "timepoint"]]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            "ROI Z-score data contain subjects/timepoints absent from the "
            f"provided design matrices. Examples: {examples}"
        )
    return merged


def current_roi_matrix(roi_data, timepoint, metric, group=-1):
    subset = roi_data.loc[
        roi_data["timepoint"].eq(timepoint)
        & roi_data["metric"].eq(metric)
        & roi_data["groups"].eq(group),
        ["subject_id", "roi", "z_score"],
    ]
    if subset.empty:
        raise ValueError(
            f"No ROI Z-scores found for {TP_LABEL[timepoint]} {metric}, "
            f"group={group}."
        )
    wide = subset.pivot(index="subject_id", columns="roi", values="z_score")
    wide = wide.sort_index(axis=1)
    wide.columns = [str(column) for column in wide.columns]
    wide.index = wide.index.astype("string")
    return wide


def prepare_metric_dataset(design, roi_data, timepoint, metric):
    mtbi_design = design.loc[design["groups"].eq(-1)].copy()
    roi_wide = current_roi_matrix(
        roi_data, timepoint=timepoint, metric=metric, group=-1
    )
    available = pd.DataFrame({"subject_id": roi_wide.index})

    data = mtbi_design.merge(
        available,
        on="subject_id",
        how="inner",
        validate="one_to_one",
    )
    data = data.dropna(subset=["GOSE_12m_bin"]).copy()
    data["GOSE_12m_bin"] = data["GOSE_12m_bin"].astype(int)

    class_counts = data["GOSE_12m_bin"].value_counts()
    if set(class_counts.index) != {0, 1}:
        raise ValueError(
            f"{TP_LABEL[timepoint]} {metric}: both outcome classes are "
            f"required; counts={class_counts.to_dict()}."
        )
    if class_counts.min() < OUTER_FOLDS:
        raise ValueError(
            f"{TP_LABEL[timepoint]} {metric}: minority class has only "
            f"{class_counts.min()} subjects, fewer than {OUTER_FOLDS}."
        )

    data = data.sort_values("subject_id").reset_index(drop=True)
    roi_wide = roi_wide.reindex(data["subject_id"])
    return data, roi_wide


def cohens_d_controls_minus_mtbi(control_values, mtbi_values, min_group_n):
    control = np.asarray(control_values, dtype=float)
    mtbi = np.asarray(mtbi_values, dtype=float)
    control = control[np.isfinite(control)]
    mtbi = mtbi[np.isfinite(mtbi)]

    if len(control) < min_group_n or len(mtbi) < min_group_n:
        return np.nan, len(control), len(mtbi)

    variance_control = np.var(control, ddof=1)
    variance_mtbi = np.var(mtbi, ddof=1)
    denominator_df = len(control) + len(mtbi) - 2
    pooled_variance = (
        (len(control) - 1) * variance_control
        + (len(mtbi) - 1) * variance_mtbi
    ) / denominator_df

    if not np.isfinite(pooled_variance) or pooled_variance <= 0:
        return np.nan, len(control), len(mtbi)

    effect = (np.mean(control) - np.mean(mtbi)) / np.sqrt(pooled_variance)
    return float(effect), len(control), len(mtbi)


def derivation_timepoints_for(current_timepoint, acute_only):
    if acute_only and current_timepoint == "00-admission":
        return ["00-admission"]
    return DERIVATION_TIMEPOINTS


def derive_fold_weights(
    roi_data,
    metric,
    current_timepoint,
    train_subject_ids,
    current_rois,
    min_group_n,
    acute_only=False,
):
    train_subject_ids = set(map(str, train_subject_ids))
    rows = []

    for roi in current_rois:
        effects = []
        detail = []
        for derivation_timepoint in derivation_timepoints_for(current_timepoint, acute_only):
            subset = roi_data.loc[
                roi_data["timepoint"].eq(derivation_timepoint)
                & roi_data["metric"].eq(metric)
                & roi_data["roi"].eq(roi),
                ["subject_id", "groups", "z_score"],
            ]
            controls = subset.loc[
                subset["groups"].eq(1), "z_score"
            ].to_numpy(dtype=float)
            training_mtbi = subset.loc[
                subset["groups"].eq(-1)
                & subset["subject_id"].isin(train_subject_ids),
                "z_score",
            ].to_numpy(dtype=float)

            effect, n_control, n_mtbi = cohens_d_controls_minus_mtbi(
                controls,
                training_mtbi,
                min_group_n=min_group_n,
            )
            detail.append(
                {
                    "derivation_timepoint": derivation_timepoint,
                    "cohens_d_control_minus_mtbi": effect,
                    "n_control": n_control,
                    "n_training_mtbi": n_mtbi,
                }
            )
            if np.isfinite(effect):
                effects.append(effect)

        if effects:
            mean_abs_d = float(np.mean(np.abs(effects)))
            mean_signed_d = float(np.mean(effects))
            direction_multiplier = float(-np.sign(mean_signed_d))
        else:
            mean_abs_d = np.nan
            mean_signed_d = np.nan
            direction_multiplier = np.nan

        rows.append(
            {
                "roi": roi,
                "mean_abs_d": mean_abs_d,
                "mean_signed_d": mean_signed_d,
                "direction_multiplier": direction_multiplier,
                "n_estimable_timepoints": len(effects),
                "details": detail,
            }
        )

    weights = pd.DataFrame(rows)
    valid = (
        weights["mean_abs_d"].notna()
        & weights["mean_abs_d"].gt(0)
        & weights["direction_multiplier"].notna()
        & weights["direction_multiplier"].ne(0)
    )
    if valid.sum() < 2:
        raise RuntimeError(
            f"{TP_LABEL[current_timepoint]} {metric}: fewer than two ROIs "
            "had estimable non-zero within-fold weights."
        )

    total_weight = weights.loc[valid, "mean_abs_d"].sum()
    weights["normalised_weight"] = 0.0
    weights.loc[valid, "normalised_weight"] = (
        weights.loc[valid, "mean_abs_d"] / total_weight
    )
    weights["coefficient"] = (
        weights["normalised_weight"]
        * weights["direction_multiplier"].fillna(0)
    )
    return weights


def make_fold_composites(roi_wide, train_indices, test_indices, weights):
    roi_order = weights["roi"].tolist()
    coefficients = weights.set_index("roi").loc[roi_order, "coefficient"]
    coefficients = coefficients.to_numpy(dtype=float)

    matrix = roi_wide.reindex(columns=roi_order).copy()
    train_matrix = matrix.iloc[train_indices].copy()
    test_matrix = matrix.iloc[test_indices].copy()

    train_medians = train_matrix.median(axis=0, skipna=True)
    missing_medians = train_medians.isna()
    if missing_medians.any():
        problematic = train_medians.index[missing_medians].tolist()
        raise RuntimeError(
            "Outer-training ROI matrix has entirely missing ROIs: "
            f"{problematic[:10]}"
        )

    train_filled = train_matrix.fillna(train_medians)
    test_filled = test_matrix.fillna(train_medians)

    train_composite = train_filled.to_numpy(dtype=float) @ coefficients
    test_composite = test_filled.to_numpy(dtype=float) @ coefficients
    return train_composite, test_composite


def sklearn_version_at_least(major, minor):
    numeric_parts = []
    for part in sklearn.__version__.split(".")[:2]:
        digits = "".join(character for character in part if character.isdigit())
        numeric_parts.append(int(digits) if digits else 0)
    while len(numeric_parts) < 2:
        numeric_parts.append(0)
    return tuple(numeric_parts[:2]) >= (major, minor)


def make_l1_logistic_regression(seed):
    common_arguments = {
        "solver": "liblinear",
        "class_weight": "balanced",
        "max_iter": 5000,
        "random_state": seed,
    }
    if sklearn_version_at_least(1, 8):
        return LogisticRegression(l1_ratio=1.0, **common_arguments)
    return LogisticRegression(penalty="l1", **common_arguments)


def make_nested_estimator(seed, inner_splits, n_jobs):
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", make_l1_logistic_regression(seed)),
        ]
    )
    inner_cv = StratifiedKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=seed,
    )
    return GridSearchCV(
        estimator=pipeline,
        param_grid={"model__C": C_GRID},
        scoring="roc_auc",
        cv=inner_cv,
        refit=True,
        n_jobs=n_jobs,
        error_score="raise",
        return_train_score=False,
    )


def feature_label(metric, feature_set):
    if feature_set == "CLINICAL":
        return "Clinical"
    if feature_set == "METRIC_ONLY":
        return f"{METRIC_LABEL[metric]} only"
    if feature_set == "CLIN_PLUS_METRIC":
        return f"Clinical + {METRIC_LABEL[metric]}"
    raise KeyError(feature_set)


def run_nested_cv(
    data,
    roi_wide,
    roi_data,
    timepoint,
    metric,
    n_jobs,
    min_group_n,
    acute_only=False,
    mode=MODE_WITHIN,
):
    fold_rows = []
    prediction_rows = []
    weight_rows = []
    outcome = data["GOSE_12m_bin"].to_numpy(dtype=int)
    current_rois = roi_wide.columns.tolist()

    for seed in SEED_LIST:
        outer_cv = StratifiedKFold(
            n_splits=OUTER_FOLDS,
            shuffle=True,
            random_state=seed,
        )
        for fold_number, (train_index, test_index) in enumerate(
            outer_cv.split(data, outcome), start=1
        ):
            train = data.iloc[train_index].copy()
            test = data.iloc[test_index].copy()
            y_train = train["GOSE_12m_bin"].to_numpy(dtype=int)
            y_test = test["GOSE_12m_bin"].to_numpy(dtype=int)

            if np.unique(y_test).size != 2:
                raise RuntimeError(
                    f"{TP_LABEL[timepoint]} {metric}, seed {seed}, fold "
                    f"{fold_number}: outer test fold contains one class."
                )

            inner_splits = min(
                INNER_FOLDS,
                int(np.bincount(y_train, minlength=2).min()),
            )
            if inner_splits < 2:
                raise RuntimeError(
                    f"{TP_LABEL[timepoint]} {metric}, seed {seed}, fold "
                    f"{fold_number}: insufficient inner-CV classes."
                )

            weights = derive_fold_weights(
                roi_data=roi_data,
                metric=metric,
                current_timepoint=timepoint,
                train_subject_ids=train["subject_id"],
                current_rois=current_rois,
                min_group_n=min_group_n,
                acute_only=acute_only,
            )
            composite_train, composite_test = make_fold_composites(
                roi_wide=roi_wide,
                train_indices=train_index,
                test_indices=test_index,
                weights=weights,
            )

            for _, weight in weights.iterrows():
                detail_by_tp = {
                    item["derivation_timepoint"]: item
                    for item in weight["details"]
                }
                weight_rows.append(
                    {
                        "timepoint_code": timepoint,
                        "timepoint": TP_LABEL[timepoint],
                        "metric": metric,
                        "seed": seed,
                        "outer_fold": fold_number,
                        "roi": weight["roi"],
                        "weight_timepoints": "_".join(derivation_timepoints_for(timepoint, acute_only)),
                        "mean_abs_d": weight["mean_abs_d"],
                        "mean_signed_d": weight["mean_signed_d"],
                        "direction_multiplier": weight[
                            "direction_multiplier"
                        ],
                        "normalised_weight": weight["normalised_weight"],
                        "coefficient": weight["coefficient"],
                        "n_estimable_timepoints": weight[
                            "n_estimable_timepoints"
                        ],
                        **{
                            f"d_{tp}": detail_by_tp.get(tp, {}).get(
                                "cohens_d_control_minus_mtbi", np.nan
                            )
                            for tp in DERIVATION_TIMEPOINTS
                        },
                        **{
                            f"n_control_{tp}": detail_by_tp.get(tp, {}).get(
                                "n_control", 0
                            )
                            for tp in DERIVATION_TIMEPOINTS
                        },
                        **{
                            f"n_training_mtbi_{tp}": detail_by_tp.get(
                                tp, {}
                            ).get("n_training_mtbi", 0)
                            for tp in DERIVATION_TIMEPOINTS
                        },
                    }
                )

            train_mode = train.copy()
            test_mode = test.copy()
            train_mode["composite"] = composite_train
            test_mode["composite"] = composite_test

            feature_map = {
                "CLINICAL": CLINICAL_COLUMNS,
                "METRIC_ONLY": ["composite"],
                "CLIN_PLUS_METRIC": CLINICAL_COLUMNS + ["composite"],
            }

            for feature_set in FEATURE_ORDER:
                columns = feature_map[feature_set]
                estimator = make_nested_estimator(
                    seed=seed * 100 + fold_number,
                    inner_splits=inner_splits,
                    n_jobs=n_jobs,
                )
                estimator.fit(train_mode[columns], y_train)
                probability = estimator.predict_proba(
                    test_mode[columns]
                )[:, 1]
                test_auc = roc_auc_score(y_test, probability)

                fold_rows.append(
                    {
                        "composite_mode": mode,
                        "timepoint_code": timepoint,
                        "timepoint": TP_LABEL[timepoint],
                        "note": TP_NOTE[timepoint],
                        "metric": metric,
                        "metric_label": METRIC_LABEL[metric],
                        "seed": seed,
                        "outer_fold": fold_number,
                        "feature_set": feature_set,
                        "feature_label": feature_label(metric, feature_set),
                        "n_train": len(train),
                        "n_test": len(test),
                        "n_train_GOSE_le_7": int((y_train == 0).sum()),
                        "n_train_GOSE_8": int((y_train == 1).sum()),
                        "n_test_GOSE_le_7": int((y_test == 0).sum()),
                        "n_test_GOSE_8": int((y_test == 1).sum()),
                        "n_features": len(columns),
                        "best_C": float(
                            estimator.best_params_["model__C"]
                        ),
                        "inner_best_auc": float(estimator.best_score_),
                        "test_auc": float(test_auc),
                    }
                )

                for subject_id, observed, score, comp_value in zip(
                    test_mode["subject_id"],
                    y_test,
                    probability,
                    composite_test,
                ):
                    prediction_rows.append(
                        {
                            "composite_mode": mode,
                            "timepoint_code": timepoint,
                            "timepoint": TP_LABEL[timepoint],
                            "note": TP_NOTE[timepoint],
                            "metric": metric,
                            "seed": seed,
                            "outer_fold": fold_number,
                            "feature_set": feature_set,
                            "subject_id": subject_id,
                            "GOSE_12m_bin": int(observed),
                            "composite_value": float(comp_value),
                            "prob_GOSE_8": float(score),
                        }
                    )

    folds = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)
    weights = pd.DataFrame(weight_rows)

    expected_fold_rows = (
        len(SEED_LIST) * OUTER_FOLDS * len(FEATURE_ORDER)
    )
    if len(folds) != expected_fold_rows:
        raise RuntimeError(
            f"{TP_LABEL[timepoint]} {metric}: expected "
            f"{expected_fold_rows} fold rows, obtained {len(folds)}."
        )
    return folds, predictions, weights


def bootstrap_mean_delta(delta, random_generator, n_boot):
    delta = np.asarray(delta, dtype=float)
    bootstrap_means = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        bootstrap_means[index] = random_generator.choice(
            delta, size=delta.size, replace=True
        ).mean()
    ci_low, ci_high = np.percentile(bootstrap_means, [2.5, 97.5])
    return float(delta.mean()), float(ci_low), float(ci_high)


def paired_contrast_results(fold_results, n_boot):
    random_generator = np.random.default_rng(42)
    rows = []
    key_columns = [
        "composite_mode",
        "timepoint_code",
        "timepoint",
        "note",
        "metric",
        "seed",
        "outer_fold",
    ]
    wide = fold_results.pivot(
        index=key_columns,
        columns="feature_set",
        values="test_auc",
    ).reset_index()

    modes = fold_results["composite_mode"].drop_duplicates().tolist()
    for mode in modes:
        for timepoint in TP_ORDER:
            for metric in METRIC_ORDER:
                subset = wide.loc[
                    wide["composite_mode"].eq(mode)
                    & wide["timepoint_code"].eq(timepoint)
                    & wide["metric"].eq(metric)
                ].copy()
                for reference, alternative in CONTRASTS:
                    paired = subset.dropna(
                        subset=[reference, alternative]
                    ).copy()
                    expected_pairs = len(SEED_LIST) * OUTER_FOLDS
                    if len(paired) != expected_pairs:
                        raise RuntimeError(
                            f"{mode}, {TP_LABEL[timepoint]} {metric}, "
                            f"{alternative}: expected {expected_pairs} paired "
                            f"folds, obtained {len(paired)}."
                        )
                    delta = (
                        paired[alternative].to_numpy(dtype=float)
                        - paired[reference].to_numpy(dtype=float)
                    )
                    mean_delta, ci_low, ci_high = bootstrap_mean_delta(
                        delta, random_generator, n_boot
                    )
                    delta_sd = float(np.std(delta, ddof=1))
                    if np.allclose(delta, 0.0, atol=1e-15, rtol=0.0):
                        paired_t_statistic = 0.0
                        paired_p_value = 1.0
                    elif np.isclose(delta_sd, 0.0, atol=1e-15, rtol=0.0):
                        paired_t_statistic = float(
                            np.copysign(np.inf, np.mean(delta))
                        )
                        paired_p_value = 0.0
                    else:
                        paired_test = stats.ttest_1samp(
                            delta,
                            popmean=0.0,
                            nan_policy="raise",
                        )
                        paired_t_statistic = float(paired_test.statistic)
                        paired_p_value = float(paired_test.pvalue)
                    contrast = (
                        f"{METRIC_LABEL[metric]}-only vs Clinical"
                        if alternative == "METRIC_ONLY"
                        else f"Clinical+{METRIC_LABEL[metric]} vs Clinical"
                    )
                    rows.append(
                        {
                            "composite_mode": mode,
                            "timepoint_code": timepoint,
                            "timepoint": TP_LABEL[timepoint],
                            "note": TP_NOTE[timepoint],
                            "metric": metric,
                            "metric_label": METRIC_LABEL[metric],
                            "contrast_type": alternative,
                            "contrast": contrast,
                            "reference_feature_set": reference,
                            "alternative_feature_set": alternative,
                            "n_paired_outer_folds": len(paired),
                            "mean_auc_reference": float(
                                paired[reference].mean()
                            ),
                            "sd_auc_reference": float(
                                paired[reference].std(ddof=1)
                            ),
                            "mean_auc_alternative": float(
                                paired[alternative].mean()
                            ),
                            "sd_auc_alternative": float(
                                paired[alternative].std(ddof=1)
                            ),
                            "mean_delta_auc": mean_delta,
                            "bootstrap_ci_low": ci_low,
                            "bootstrap_ci_high": ci_high,
                            "paired_t_statistic": paired_t_statistic,
                            "p_paired_t": paired_p_value,
                        }
                    )
    return pd.DataFrame(rows)


def apply_bh(p_values):
    p_values = np.asarray(p_values, dtype=float)
    if p_values.size == 0:
        return np.asarray([], dtype=float)
    if not np.all(np.isfinite(p_values)):
        raise ValueError("BH-FDR received non-finite p-values.")
    order = np.argsort(p_values)
    ranked = (
        p_values[order]
        * len(p_values)
        / np.arange(1, len(p_values) + 1)
    )
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    adjusted = np.empty_like(ranked)
    adjusted[order] = ranked
    return adjusted


def add_fdr_families(results):
    results = results.copy()
    results["q_bh_primary_4test"] = np.nan
    results["q_bh_allmetrics_12test"] = np.nan
    results["inferential_role"] = "descriptive_concurrent"

    prospective = results["timepoint_code"].isin(PROSPECTIVE_TIMEPOINTS)
    primary = prospective & results["metric"].eq("FD")
    if int(primary.sum()) != 4:
        raise RuntimeError(
            "FD primary family must contain four tests; "
            f"found {int(primary.sum())}."
        )
    if int(prospective.sum()) != 12:
        raise RuntimeError(
            "All-metric prospective family must contain 12 tests; "
            f"found {int(prospective.sum())}."
        )

    results.loc[primary, "q_bh_primary_4test"] = apply_bh(
        results.loc[primary, "p_paired_t"].to_numpy(dtype=float)
    )
    results.loc[prospective, "q_bh_allmetrics_12test"] = apply_bh(
        results.loc[prospective, "p_paired_t"].to_numpy(dtype=float)
    )
    results.loc[primary, "inferential_role"] = "principal_primary_FD"
    results.loc[
        prospective & ~results["metric"].eq("FD"),
        "inferential_role",
    ] = "principal_secondary_metric"

    results["fdr_sig_primary_4test"] = results[
        "q_bh_primary_4test"
    ].lt(0.05)
    results["fdr_sig_allmetrics_12test"] = results[
        "q_bh_allmetrics_12test"
    ].lt(0.05)
    return results


def make_summary(fold_results):
    return (
        fold_results.groupby(
            [
                "composite_mode",
                "timepoint_code",
                "timepoint",
                "note",
                "metric",
                "metric_label",
                "feature_set",
                "feature_label",
            ],
            as_index=False,
        )
        .agg(
            mean_test_auc=("test_auc", "mean"),
            sd_test_auc=("test_auc", "std"),
            n_outer_folds=("test_auc", "size"),
        )
    )


def plot_results(summary, contrasts, outdir, save_tiff, tiff_dpi, prefix, title):
    modes = summary["composite_mode"].drop_duplicates().tolist()
    figure, axes = plt.subplots(
        len(modes),
        2,
        figsize=(14, 5.2 * len(modes)),
        squeeze=False,
    )
    x = np.arange(len(TP_ORDER))

    for row_index, mode in enumerate(modes):
        axis_auc = axes[row_index, 0]
        axis_delta = axes[row_index, 1]
        mode_summary = summary.loc[summary["composite_mode"].eq(mode)]
        mode_results = contrasts.loc[contrasts["composite_mode"].eq(mode)]

        width = 0.10
        specs = []
        for metric in METRIC_ORDER:
            specs.extend(
                [
                    (metric, "METRIC_ONLY", "o"),
                    (metric, "CLIN_PLUS_METRIC", "//"),
                ]
            )
        offsets = (
            np.arange(len(specs)) - (len(specs) - 1) / 2
        ) * width

        clinical = mode_summary.loc[
            mode_summary["metric"].eq("FD")
            & mode_summary["feature_set"].eq("CLINICAL")
        ].set_index("timepoint_code").reindex(TP_ORDER)
        axis_auc.plot(
            x,
            clinical["mean_test_auc"],
            color="black",
            marker="o",
            linewidth=1.5,
            label="Clinical",
        )

        for offset, (metric, feature_set, hatch) in zip(offsets, specs):
            subset = mode_summary.loc[
                mode_summary["metric"].eq(metric)
                & mode_summary["feature_set"].eq(feature_set)
            ].set_index("timepoint_code").reindex(TP_ORDER)
            label = (
                f"{METRIC_LABEL[metric]} only"
                if feature_set == "METRIC_ONLY"
                else f"Clinical + {METRIC_LABEL[metric]}"
            )
            axis_auc.bar(
                x + offset,
                subset["mean_test_auc"],
                width * 0.88,
                yerr=subset["sd_test_auc"],
                capsize=2,
                color=METRIC_COLOR[metric],
                alpha=0.75 if feature_set == "METRIC_ONLY" else 0.45,
                hatch=None if hatch == "o" else hatch,
                edgecolor="black",
                linewidth=0.3,
                label=label,
            )

        axis_auc.axhline(0.5, color="grey", linestyle=":")
        axis_auc.set_ylim(0.25, 1.0)
        axis_auc.set_xticks(x)
        axis_auc.set_xticklabels([TP_LABEL[tp] for tp in TP_ORDER])
        axis_auc.set_ylabel("Mean outer-fold ROC-AUC (+/- SD)")
        axis_auc.set_title(f"{mode}: model performance", loc="left")
        axis_auc.legend(frameon=False, fontsize=8, ncol=2)

        metric_offsets = {"FD": -0.16, "FA": 0.0, "FWFA": 0.16}
        for metric in METRIC_ORDER:
            for contrast_type, marker in [
                ("METRIC_ONLY", "o"),
                ("CLIN_PLUS_METRIC", "s"),
            ]:
                subset = mode_results.loc[
                    mode_results["metric"].eq(metric)
                    & mode_results["contrast_type"].eq(contrast_type)
                ].set_index("timepoint_code").reindex(TP_ORDER)
                means = subset["mean_delta_auc"].to_numpy(dtype=float)
                lower = means - subset["bootstrap_ci_low"].to_numpy(dtype=float)
                upper = subset["bootstrap_ci_high"].to_numpy(dtype=float) - means
                label = (
                    f"{METRIC_LABEL[metric]} only"
                    if contrast_type == "METRIC_ONLY"
                    else f"Clinical + {METRIC_LABEL[metric]}"
                )
                axis_delta.errorbar(
                    x + metric_offsets[metric],
                    means,
                    yerr=np.vstack([lower, upper]),
                    fmt=marker,
                    linestyle="none",
                    color=METRIC_COLOR[metric],
                    alpha=1.0 if metric == "FD" else 0.65,
                    capsize=3,
                    label=label,
                )
        axis_delta.axhline(0, color="black", linewidth=0.8)
        axis_delta.set_xticks(x)
        axis_delta.set_xticklabels([TP_LABEL[tp] for tp in TP_ORDER])
        axis_delta.set_ylabel("Delta AUC vs Clinical")
        axis_delta.set_title(f"{mode}: incremental discrimination", loc="left")
        axis_delta.legend(frameon=False, fontsize=8, ncol=2)

        for axis in (axis_auc, axis_delta):
            axis.grid(True, axis="y", alpha=0.2, linestyle=":")
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

    figure.suptitle(title, fontweight="bold")
    figure.tight_layout(rect=[0, 0, 1, 0.97])

    png_path = outdir / f"{prefix}_figure.png"
    figure.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[saved] {png_path}")
    if save_tiff:
        tiff_path = outdir / f"{prefix}_figure.tiff"
        figure.savefig(
            tiff_path,
            dpi=tiff_dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        print(f"[saved] {tiff_path}")
    plt.close(figure)


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print("[info] Outcome coding: 0=GOSE<=7; 1=GOSE8")
    print(
        "[info] ROI weights/signs are re-derived inside each outer "
        "training fold."
    )
    acute_only = args.acute_only_weights
    mode = "within_fold_rederived_72hOnly_for_72h" if acute_only else MODE_WITHIN
    prefix = ("gose12_ml_rederived_72hOnlyWeights" if acute_only
              else "gose12_ml_rederived_72h_3m")
    if acute_only:
        print("[info] Weight derivation: 72-h imaging uses 72-h effects only; "
              "3-m and 12-m imaging use 72-h and 3-m effects (unchanged)")
    else:
        print("[info] Weight derivation timepoints: 72 h and 3 m only")

    design_map = {
        "00-admission": load_full_design_matrix(args.dm_72h, "72 h"),
        "03-months": load_full_design_matrix(args.dm_3m, "3 m"),
        "12-months": load_full_design_matrix(args.dm_12m, "12 m"),
    }
    validate_cross_matrix_groups_and_outcomes(design_map)

    roi_data = load_roi_z(
        args.roi_z_csv,
        roi_col=args.roi_col,
        z_col=args.z_col,
    )
    roi_data = attach_group_labels(roi_data, design_map)

    all_folds = []
    all_predictions = []
    all_weights = []

    for timepoint in TP_ORDER:
        for metric in METRIC_ORDER:
            data, roi_wide = prepare_metric_dataset(
                design=design_map[timepoint],
                roi_data=roi_data,
                timepoint=timepoint,
                metric=metric,
            )
            counts = data["GOSE_12m_bin"].value_counts().to_dict()
            print(
                f"[info] {TP_LABEL[timepoint]} ({TP_NOTE[timepoint]}) "
                f"{metric}: n={len(data)}, GOSE<=7={counts.get(0, 0)}, "
                f"GOSE8={counts.get(1, 0)}, ROIs={roi_wide.shape[1]}"
            )
            folds, predictions, weights = run_nested_cv(
                data=data,
                roi_wide=roi_wide,
                roi_data=roi_data,
                timepoint=timepoint,
                metric=metric,
                n_jobs=args.n_jobs,
                min_group_n=args.min_group_n_for_d,
                acute_only=acute_only,
                mode=mode,
            )
            all_folds.append(folds)
            all_predictions.append(predictions)
            all_weights.append(weights)

    fold_results = pd.concat(all_folds, ignore_index=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    weights = pd.concat(all_weights, ignore_index=True)
    contrasts = paired_contrast_results(fold_results, n_boot=args.n_boot)
    contrasts = add_fdr_families(contrasts)
    summary = make_summary(fold_results)

    folds_path = args.outdir / f"{prefix}_fold_aucs.csv"
    predictions_path = args.outdir / f"{prefix}_predictions.csv"
    summary_path = args.outdir / f"{prefix}_summary.csv"
    results_path = args.outdir / f"{prefix}_results.csv"
    weights_path = args.outdir / f"{prefix}_weights.csv"

    fold_results.to_csv(folds_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    summary.to_csv(summary_path, index=False)
    contrasts.to_csv(results_path, index=False)
    weights.to_csv(weights_path, index=False)

    for path in [
        folds_path,
        predictions_path,
        summary_path,
        results_path,
        weights_path,
    ]:
        print(f"[saved] {path}")

    display_columns = [
        "composite_mode",
        "timepoint",
        "note",
        "metric",
        "contrast",
        "mean_delta_auc",
        "bootstrap_ci_low",
        "bootstrap_ci_high",
        "p_paired_t",
        "q_bh_primary_4test",
        "q_bh_allmetrics_12test",
        "inferential_role",
    ]
    print("\n=== PAIRED DELTA-AUC CONTRASTS ===")
    print(
        contrasts[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6g}",
        )
    )

    plot_results(
        summary=summary,
        contrasts=contrasts,
        outdir=args.outdir,
        save_tiff=args.save_tiff,
        tiff_dpi=args.tiff_dpi,
        prefix=prefix,
        title=("12-month GOSE classification: 72-h composites from 72-h effects only"
               if acute_only else
               "12-month GOSE classification: within-fold composites "
               "derived from 72-hour and 3-month effects"),
    )
    print("[DONE]")


if __name__ == "__main__":
    main()