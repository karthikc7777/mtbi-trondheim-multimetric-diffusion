#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
normative_zscores_MD_FWMD_baseline_forward_crosssectional_v3.py
=======================================================

Baseline-forward normative modelling for MD and FW-MD using available
cross-sectional subject × ROI means, with corrected age-covariate handling
and selectable Z-score reference mode.

Why this version exists
-----------------------
If age_z and age2_z were z-scored separately within each timepoint design matrix,
then a baseline-trained coefficient is applied to differently scaled variables at
3m/12m. That is not ideal.

This script avoids that problem by creating model covariates with one consistent
scale before fitting the baseline-forward normative model.

v2 additions
------------
Adds a --zscore-mode flag controlling how the published `normative_z` column is
computed at each timepoint.

  --zscore-mode raw            (DEFAULT)
      normative_z = raw_z_baseline_model
      This is the single-visit Z-score aligned with Bučková et al. (2025,
      eLife, doi:10.7554/eLife.95823.4) Equation 7. The baseline-trained
      model is applied forward and the per-subject deviation is taken
      directly as Z relative to baseline-control residual SD.
      No contemporaneous re-centring or rescaling against follow-up
      controls. Control drift across timepoints is reported transparently
      in normative_control_reference_by_timepoint.csv but is NOT removed
      from individual Z-scores.

  --zscore-mode re-referenced
      normative_z = (raw_z_baseline_model - ctrl_mean_tp) / ctrl_sd_tp
      Centred and rescaled using the contemporaneous control distribution
      at each follow-up timepoint. This was the behaviour of the previous
      pipeline version. Retained for sensitivity comparisons only.

Regardless of mode, the following diagnostic columns are written on every
output row so drift can be audited at the subject level:
  raw_z_baseline_model
  control_raw_z_mean_at_timepoint
  control_raw_z_sd_at_timepoint
  normative_reference_status
  zscore_mode_used

Age handling
------------
Default: --age-mode auto

1. If a raw age column is available, the script uses baseline-control scaling:
     age_model_z = (age_raw - mean_baseline_control_age_raw) / sd_baseline_control_age_raw

   Then it builds an age-squared term in the same fixed baseline scale:
     age2_model_z = orthogonalised and z-scored age_model_z^2
                    using baseline controls only

   The same transformation is applied to all timepoints.

2. If raw age is not available, the script falls back to:
     --age-mode freeze-baseline-z

   This uses each subject's 00-admission age_z and age2_z at all timepoints.
   This is not perfect because it ignores small chronological ageing between
   visits, but it prevents the larger problem of applying baseline coefficients
   to timepoint-specific z-scales.

Main model
----------
For each metric × ROI:
  train in 00-admission controls only:
    value ~ age_model_z + age2_model_z + sex_binary + MR_update

Then:
  - keep the baseline model fixed
  - forward-apply to all subjects at 72h, 3m and 12m
  - compute raw baseline-model Z-score (raw_z_baseline_model)
  - publish `normative_z` either as raw_z_baseline_model (raw mode)
    or as the re-referenced value (re-referenced mode)

Run
---
# DEFAULT: raw single-visit Z (Bučková Eq. 7 alignment)
python normative_zscores_MD_FWMD_baseline_forward_crosssectional_v3.py   --template-root /path/to/mTBI_Trondheim   --input-csv /path/to/mTBI_Trondheim/normative_modelling_crosssectional_inputs_MRupdate/crosssectional_roi_means_all_metrics_long_with_raw_age_at_scan.csv  --age-mode raw-baseline-scale

# SENSITIVITY: previous re-referenced behaviour
python normative_zscores_MD_FWMD_baseline_forward_crosssectional_v3.py \
  --template-root /path/to/mTBI_Trondheim \
  --input-csv /path/to/mTBI_Trondheim/normative_modelling_crosssectional_inputs_MRupdate.csv \
  --age-mode raw-baseline-scale \
  --zscore-mode re-referenced \
  --outdir ../normative_modelling_baseline_forward_crosssectional_MRupdate_rereferenced

Optional:
  --age-mode auto | raw-baseline-scale | freeze-baseline-z
  --zscore-mode raw | re-referenced

Outputs
-------
<template-root>/normative_modelling_baseline_forward_crosssectional_MRupdate_MD_FWMD/
  normative_zscores_MD_FWMD_long.csv
  normative_zscores_MD.csv
  normative_zscores_FWMD.csv
  normative_model_summaries_MD_FWMD.csv
  normative_model_warnings_MD_FWMD.csv
  normative_control_reference_by_timepoint_MD_FWMD.csv
  normative_zscores_summary_MD_FWMD.csv
  age_covariate_scaling_audit_MD_FWMD.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


TIMEPOINTS = ["00-admission", "03-months", "12-months"]
BASELINE_TP = "00-admission"

METRIC_ALIASES = {
    "MD": "MD",
    "MEAN DIFFUSIVITY": "MD",
    "MEAN_DIFFUSIVITY": "MD",
    "MEANDIFFUSIVITY": "MD",
    "FWMD": "FWMD",
    "FW-MD": "FWMD",
    "FW_MD": "FWMD",
    "MD_fwe": "FWMD",
    "MD-FWE": "FWMD",
    "MDFWE": "FWMD",
    "FREEWATERMD": "FWMD",
    "FREE-WATER-MD": "FWMD",
    "FREE_WATER_MD": "FWMD",
}


RAW_AGE_CANDIDATES = [
    # Preferred column in the updated ROI-means CSV
    "raw_age_at_scan",

    # Useful fallback if only baseline age was merged
    "raw_age_00admission",
    "raw_age",

    # Other common names
    "age",
    "Age",
    "AGE",
    "age_years",
    "Age_years",
    "age_at_scan",
    "age_scan",
    "scan_age",
    "age_in_years",
    "age_injury_plus_scan",
    "age_at_MRI",
]


def norm_subject_id(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = re.sub(r"^sub[-_]?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.(mif|nii|nii\.gz|csv)$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"_(FA|FA_fwe|fwe|FWFA|FAFWE|FD|MD|MD_fwe|MDFWE|FWMD)$", "", s, flags=re.IGNORECASE)
    if s.endswith(".0"):
        s = s[:-2]
    return s


def norm_metric(x) -> str:
    if pd.isna(x):
        return ""
    raw = str(x).strip()
    upper = raw.upper()
    aliases_upper = {str(k).upper(): v for k, v in METRIC_ALIASES.items()}
    return aliases_upper.get(upper, raw)


def group_label_from_groups(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().lower()
    if s in {"1", "1.0", "control", "controls", "hc", "healthy control", "healthy controls"}:
        return "Control"
    if s in {"-1", "-1.0", "tbi", "mtbi", "patient", "patients"}:
        return "TBI"
    return str(x)


def first_existing_col(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c

    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]

    if required:
        raise ValueError(f"Missing column. Tried {candidates}; available: {list(df.columns)}")
    return None


def safe_float_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def pick_covariates(train: pd.DataFrame, requested: Sequence[str]) -> Tuple[List[str], List[str]]:
    used = []
    dropped = []

    for c in requested:
        if c not in train.columns:
            dropped.append(f"{c}:missing")
            continue

        x = safe_float_series(train[c])
        if x.notna().sum() < 5:
            dropped.append(f"{c}:too_few_nonmissing")
        elif x.nunique(dropna=True) < 2:
            dropped.append(f"{c}:nonvarying_in_baseline_controls")
        else:
            used.append(c)

    return used, dropped


def fit_ols(train: pd.DataFrame, y_col: str, covariates: Sequence[str]):
    cols = list(covariates)
    model_df = train[[y_col] + cols].copy()
    for c in [y_col] + cols:
        model_df[c] = safe_float_series(model_df[c])

    model_df = model_df.dropna(subset=[y_col] + cols)

    n = len(model_df)
    p = 1 + len(cols)

    if n <= p + 2:
        return np.array([]), [], np.nan, n, f"too_few_baseline_controls:n={n}:p={p}"

    y = model_df[y_col].to_numpy(float)
    X = np.column_stack([np.ones(n)] + [model_df[c].to_numpy(float) for c in cols])

    try:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    except Exception as e:
        return np.array([]), [], np.nan, n, f"lstsq_failed:{type(e).__name__}:{str(e)[:120]}"

    resid = y - X @ beta
    resid_sd = float(np.sqrt(np.sum(resid ** 2) / max(n - p, 1)))

    if not np.isfinite(resid_sd) or resid_sd <= 0:
        return beta, ["intercept"] + cols, np.nan, n, "invalid_residual_sd"

    return beta, ["intercept"] + cols, resid_sd, n, "ok"


def predict_ols(df: pd.DataFrame, beta: np.ndarray, design_cols: Sequence[str]) -> np.ndarray:
    n = len(df)
    X_parts = []
    for c in design_cols:
        if c == "intercept":
            X_parts.append(np.ones(n))
        else:
            X_parts.append(safe_float_series(df[c]).to_numpy(float))
    return np.column_stack(X_parts) @ beta


def prepare_age_covariates(
    df: pd.DataFrame,
    age_mode: str,
    baseline_tp: str = BASELINE_TP,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Create age_model_z and age2_model_z with consistent scaling.

    Returns:
      df, audit_df, mode_used
    """
    out = df.copy()
    audit_rows = []

    # Select a raw-age column based on usable baseline-control values rather
    # than merely selecting the first column name that exists. Some ROI-summary
    # files contain an empty raw_age_at_scan column alongside a populated
    # raw_age_00admission or raw_age column.
    existing_raw_age_cols = [
        c for c in RAW_AGE_CANDIDATES
        if c in out.columns
    ]

    raw_age_candidate_counts = {}
    raw_age_col = None

    unique_age_rows = (
        out[["subject_id", "timepoint", "group_label"] + existing_raw_age_cols]
        .drop_duplicates(subset=["subject_id", "timepoint"])
        .copy()
        if existing_raw_age_cols
        else pd.DataFrame()
    )

    for candidate in existing_raw_age_cols:
        candidate_values = safe_float_series(unique_age_rows[candidate])
        usable = (
            unique_age_rows["timepoint"].eq(baseline_tp)
            & unique_age_rows["group_label"].eq("Control")
            & candidate_values.notna()
        )
        n_usable = int(usable.sum())
        raw_age_candidate_counts[candidate] = n_usable
        if raw_age_col is None and n_usable >= 5:
            raw_age_col = candidate

    if age_mode == "auto":
        mode = (
            "raw-baseline-scale"
            if raw_age_col is not None
            else "freeze-baseline-z"
        )
    else:
        mode = age_mode

    audit_rows.append({"item": "requested_age_mode", "value": age_mode})
    audit_rows.append({"item": "age_mode_used", "value": mode})
    audit_rows.append({
        "item": "raw_age_column_detected",
        "value": raw_age_col if raw_age_col is not None else "",
    })
    for candidate, n_usable in raw_age_candidate_counts.items():
        audit_rows.append({
            "item": f"baseline_control_nonmissing_{candidate}",
            "value": n_usable,
        })

    if age_mode == "auto" and raw_age_col is None:
        print(
            "[warning] No raw-age column had at least five usable baseline "
            "controls; falling back to --age-mode freeze-baseline-z."
        )
        if raw_age_candidate_counts:
            print(
                "[info] baseline-control raw-age counts: "
                + ", ".join(
                    f"{k}={v}"
                    for k, v in raw_age_candidate_counts.items()
                )
            )

    if mode == "raw-baseline-scale":
        if raw_age_col is None:
            counts = ", ".join(
                f"{k}={v}"
                for k, v in raw_age_candidate_counts.items()
            ) or "no candidate columns present"
            raise ValueError(
                "--age-mode raw-baseline-scale was requested, but no raw-age "
                "column had at least five non-missing baseline-control values. "
                f"Candidate counts: {counts}. Tried: {RAW_AGE_CANDIDATES}"
            )

        out["age_raw_for_model"] = safe_float_series(out[raw_age_col])

        # Use one row per subject/timepoint to avoid ROI duplication affecting means/SDs.
        unique_rows = (
            out[["subject_id", "timepoint", "group_label", "age_raw_for_model"]]
            .drop_duplicates(subset=["subject_id", "timepoint"])
            .copy()
        )
        base_ctrl = unique_rows[
            unique_rows["timepoint"].eq(baseline_tp)
            & unique_rows["group_label"].eq("Control")
        ].dropna(subset=["age_raw_for_model"]).copy()

        if len(base_ctrl) < 5:
            raise ValueError(f"Too few baseline controls with raw age for scaling: n={len(base_ctrl)}")

        age_mean = float(base_ctrl["age_raw_for_model"].mean())
        age_sd = float(base_ctrl["age_raw_for_model"].std(ddof=1))

        if not np.isfinite(age_sd) or age_sd <= 0:
            raise ValueError("Invalid baseline-control raw-age SD.")

        out["age_model_z"] = (out["age_raw_for_model"] - age_mean) / age_sd

        # Orthogonalised age^2 term:
        # Fit age_model_z^2 ~ age_model_z in baseline controls, then apply residualisation
        # to all rows, then z-score residuals using baseline controls.
        unique_age = (
            out[["subject_id", "timepoint", "group_label", "age_model_z"]]
            .drop_duplicates(subset=["subject_id", "timepoint"])
            .dropna(subset=["age_model_z"])
            .copy()
        )
        unique_base_ctrl = unique_age[
            unique_age["timepoint"].eq(baseline_tp)
            & unique_age["group_label"].eq("Control")
        ].copy()

        x = unique_base_ctrl["age_model_z"].to_numpy(float)
        y = x ** 2
        X = np.column_stack([np.ones(len(x)), x])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)

        age2_raw_all = safe_float_series(out["age_model_z"]).to_numpy(float) ** 2
        age2_pred_all = b[0] + b[1] * safe_float_series(out["age_model_z"]).to_numpy(float)
        out["age2_model_orth_raw"] = age2_raw_all - age2_pred_all

        base_ctrl_age2 = out[
            out["timepoint"].eq(baseline_tp)
            & out["group_label"].eq("Control")
        ][["subject_id", "age2_model_orth_raw"]].drop_duplicates(subset=["subject_id"]).copy()

        age2_mean = float(base_ctrl_age2["age2_model_orth_raw"].mean())
        age2_sd = float(base_ctrl_age2["age2_model_orth_raw"].std(ddof=1))

        if not np.isfinite(age2_sd) or age2_sd <= 0:
            raise ValueError("Invalid baseline-control orthogonal age2 SD.")

        out["age2_model_z"] = (out["age2_model_orth_raw"] - age2_mean) / age2_sd

        audit_rows += [
            {"item": "raw_age_baseline_control_n", "value": len(base_ctrl)},
            {"item": "raw_age_baseline_control_mean", "value": age_mean},
            {"item": "raw_age_baseline_control_sd", "value": age_sd},
            {"item": "age2_orth_baseline_control_mean", "value": age2_mean},
            {"item": "age2_orth_baseline_control_sd", "value": age2_sd},
            {"item": "age2_orth_intercept", "value": float(b[0])},
            {"item": "age2_orth_age_slope", "value": float(b[1])},
        ]

    elif mode == "freeze-baseline-z":
        if "age_z" not in out.columns or "age2_z" not in out.columns:
            raise ValueError(
                "--age-mode freeze-baseline-z requires age_z and age2_z in the input CSV."
            )

        out["age_z_original"] = safe_float_series(out["age_z"])
        out["age2_z_original"] = safe_float_series(out["age2_z"])

        # Get one baseline age_z/age2_z per subject.
        base_age = (
            out[out["timepoint"].eq(baseline_tp)]
            [["subject_id", "age_z_original", "age2_z_original"]]
            .dropna(subset=["subject_id"])
            .drop_duplicates(subset=["subject_id"])
            .rename(columns={
                "age_z_original": "baseline_age_z_for_model",
                "age2_z_original": "baseline_age2_z_for_model",
            })
        )

        out = out.merge(base_age, on="subject_id", how="left", validate="many_to_one")

        out["age_model_z"] = out["baseline_age_z_for_model"]
        out["age2_model_z"] = out["baseline_age2_z_for_model"]

        # Fallback for subjects without baseline rows.
        missing_age = out["age_model_z"].isna()
        missing_age2 = out["age2_model_z"].isna()

        out.loc[missing_age, "age_model_z"] = out.loc[missing_age, "age_z_original"]
        out.loc[missing_age2, "age2_model_z"] = out.loc[missing_age2, "age2_z_original"]

        audit_rows += [
            {"item": "subjects_with_baseline_age_z", "value": base_age["subject_id"].nunique()},
            {"item": "rows_without_baseline_age_z_used_original_age_z", "value": int(missing_age.sum())},
            {"item": "rows_without_baseline_age2_z_used_original_age2_z", "value": int(missing_age2.sum())},
            {"item": "note", "value": "age_model_z/age2_model_z are frozen to each subject's 00-admission z values"},
        ]

    else:
        raise ValueError(f"Unknown age-mode: {age_mode}")

    # Diagnostics: same-subject changes across timepoints for original vs corrected age z.
    diag = (
        out[["subject_id", "timepoint", "age_z" if "age_z" in out.columns else "age_model_z", "age_model_z"]]
        .drop_duplicates(subset=["subject_id", "timepoint"])
        .copy()
    )
    if "age_z" in diag.columns:
        wide_orig = diag.pivot_table(index="subject_id", columns="timepoint", values="age_z", aggfunc="first")
        for tp in ["03-months", "12-months"]:
            if baseline_tp in wide_orig.columns and tp in wide_orig.columns:
                delta = wide_orig[tp] - wide_orig[baseline_tp]
                audit_rows.append({"item": f"original_age_z_delta_{tp}_minus_baseline_mean", "value": float(delta.mean(skipna=True))})
                audit_rows.append({"item": f"original_age_z_delta_{tp}_minus_baseline_median", "value": float(delta.median(skipna=True))})

    wide_model = (
        out[["subject_id", "timepoint", "age_model_z"]]
        .drop_duplicates(subset=["subject_id", "timepoint"])
        .pivot_table(index="subject_id", columns="timepoint", values="age_model_z", aggfunc="first")
    )
    for tp in ["03-months", "12-months"]:
        if baseline_tp in wide_model.columns and tp in wide_model.columns:
            delta = wide_model[tp] - wide_model[baseline_tp]
            audit_rows.append({"item": f"model_age_z_delta_{tp}_minus_baseline_mean", "value": float(delta.mean(skipna=True))})
            audit_rows.append({"item": f"model_age_z_delta_{tp}_minus_baseline_median", "value": float(delta.median(skipna=True))})

    return out, pd.DataFrame(audit_rows), mode


def read_gose_lookup(template_root: Path) -> pd.DataFrame:
    tag_map = {
        "00-admission": ["00admission", "00-admission", "00_admission"],
        "03-months": ["03months", "03-months", "03_months"],
        "12-months": ["12months", "12-months", "12_months"],
    }

    frames = []

    for tp in TIMEPOINTS:
        base = template_root / tp / "template_space" / "fod_template"
        candidates = []
        for tag in tag_map[tp]:
            candidates += [
                # New clinical + GOSE filenames.
                # 00-admission files may be named ...PTA_cat_GCS_GOSE_clean.csv,
                # while 03/12-month files may be named ...PTA_cat_GCS_clean_GOSE_clean.csv.
                base / f"design_matrix_{tag}_modelarray_exluded_FA_v2_with_previousMTBI_PTA_cat_GCS_GOSE_clean.csv",
                base / f"design_matrix_{tag}_modelarray_excluded_FA_v2_with_previousMTBI_PTA_cat_GCS_GOSE_clean.csv",
                base / f"design_matrix_{tag}_modelarray_exluded_FA_v2_with_previousMTBI_PTA_cat_GCS_clean_GOSE_clean.csv",
                base / f"design_matrix_{tag}_modelarray_excluded_FA_v2_with_previousMTBI_PTA_cat_GCS_clean_GOSE_clean.csv",

                # Original GOSE files
                base / f"design_matrix_{tag}_modelarray_exluded_FA_v2_with_GOSE_bin.csv",
                base / f"design_matrix_{tag}_modelarray_excluded_FA_v2_with_GOSE_bin.csv",

                # Fallback old names
                base / f"design_matrix_{tag}_modelarray_exluded_FA_v2.csv",
                base / f"design_matrix_{tag}_modelarray_excluded_FA_v2.csv",
            ]

        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            continue

        try:
            d = pd.read_csv(path)
        except Exception:
            continue

        d.columns = [str(c).strip() for c in d.columns]

        sid_col = first_existing_col(d, ["subject_id", "subject", "participant_id", "id"], required=False)
        if sid_col is None:
            src_col = first_existing_col(d, ["source_file", "filename", "file"], required=False)
            if src_col is None:
                continue
            d["subject_id"] = d[src_col].map(lambda x: norm_subject_id(Path(str(x)).stem))
        else:
            d["subject_id"] = d[sid_col].map(norm_subject_id)

        keep = pd.DataFrame({"subject_id": d["subject_id"]})
        for c in ["GOSE_bin", "GOSE_3months", "GOSE", "groups", "group", "previousMTBI", "PTA_cat", "GCS"]:
            if c in d.columns:
                keep[c] = d[c]

        keep["gose_source_timepoint"] = tp
        keep["gose_source_file"] = str(path)
        frames.append(keep)

    if not frames:
        return pd.DataFrame(columns=["subject_id"])

    out = pd.concat(frames, ignore_index=True)
    out["subject_id"] = out["subject_id"].map(norm_subject_id)
    out = out[out["subject_id"].ne("")].copy()

    if "GOSE_bin" in out.columns:
        out["has_gose"] = pd.to_numeric(out["GOSE_bin"], errors="coerce").notna().astype(int)
        out = out.sort_values(["subject_id", "has_gose"], ascending=[True, False])
        out = out.groupby("subject_id", as_index=False).first().drop(columns=["has_gose"])
    else:
        out = out.groupby("subject_id", as_index=False).first()

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-root", default="/path/to/mTBI_Trondheim")
    ap.add_argument("--input-csv", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--metrics", nargs="+", default=["MD", "FWMD"])
    ap.add_argument(
        "--covariates",
        nargs="+",
        default=["age_model_z", "age2_model_z", "sex_binary", "MR_update"],
        help=(
            "Default uses corrected age covariates. Avoid using raw age_z/age2_z here "
            "unless you are sure they are consistently scaled across timepoints."
        ),
    )
    ap.add_argument(
        "--age-mode",
        choices=["auto", "raw-baseline-scale", "freeze-baseline-z"],
        default="auto",
        help=(
            "auto: use raw age if available, otherwise freeze each subject's baseline age_z/age2_z. "
            "raw-baseline-scale: use raw age scaled by baseline controls. "
            "freeze-baseline-z: use 00-admission age_z/age2_z at all timepoints."
        ),
    )
    ap.add_argument(
        "--zscore-mode",
        choices=["raw", "re-referenced"],
        default="raw",
        help=(
            "How to compute the published `normative_z` column. "
            "raw (DEFAULT): single-visit Z from the baseline-trained model, "
            "aligned with Bučková et al. 2025 Eq. 7. Drift across timepoints "
            "is reported transparently but not removed. "
            "re-referenced: previous behaviour; centre and rescale at each "
            "timepoint against contemporaneous controls. Retained for "
            "sensitivity comparisons only."
        ),
    )
    ap.add_argument("--exclude-subjects", nargs="*", default=[])
    ap.add_argument("--min-baseline-controls", type=int, default=10)
    ap.add_argument("--min-timepoint-controls", type=int, default=5)
    args = ap.parse_args()

    template_root = Path(args.template_root)
    if args.input_csv:
        input_csv = Path(args.input_csv)
    else:
        input_dir = (
            template_root
            / "normative_modelling_crosssectional_inputs_MRupdate"
        )
        candidates = [
            input_dir
            / "crosssectional_roi_means_MD_FWMD_long_with_raw_age_at_scan.csv",
            input_dir / "crosssectional_roi_means_MD_FWMD_long.csv",
            input_dir
            / "crosssectional_roi_means_all_metrics_long_with_raw_age_at_scan.csv",
            input_dir / "crosssectional_roi_means_all_metrics_long.csv",
        ]
        input_csv = next(
            (candidate for candidate in candidates if candidate.is_file()),
            candidates[0],
        )

    outdir = Path(args.outdir) if args.outdir else (
        template_root
        / "normative_modelling_baseline_forward_crosssectional_MRupdate_MD_FWMD"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    metrics = [norm_metric(m) for m in args.metrics]
    allowed_metrics = {"MD", "FWMD"}
    unsupported = sorted(set(metrics).difference(allowed_metrics))
    if unsupported:
        raise ValueError(
            "This script is restricted to MD and FWMD. "
            f"Unsupported metrics: {unsupported}"
        )

    print("=== MD/FW-MD baseline-forward normative modelling, age-fixed, v3 ===")
    print(f"template_root : {template_root}")
    print(f"input_csv     : {input_csv}")
    print(f"outdir        : {outdir}")
    print(f"metrics       : {metrics}")
    print(f"covariates    : {args.covariates}")
    print(f"age_mode      : {args.age_mode}")
    print(f"zscore_mode   : {args.zscore_mode}")
    print(f"exclude       : {args.exclude_subjects}")
    print("===========================================================================")

    df = pd.read_csv(input_csv)
    df.columns = [str(c).strip() for c in df.columns]
    print(f"[info] input columns: {list(df.columns)}")

    required = {"subject_id", "timepoint", "roi", "metric", "value"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Input missing columns: {missing}. Available: {list(df.columns)}")

    df["subject_id"] = df["subject_id"].map(norm_subject_id)

    original_metric_values = sorted(
        df["metric"].dropna().astype(str).str.strip().unique().tolist()
    )
    print(f"[info] original metric labels: {original_metric_values}")

    df["metric"] = df["metric"].map(norm_metric)
    normalised_metric_values = sorted(
        df["metric"].dropna().astype(str).str.strip().unique().tolist()
    )
    print(f"[info] normalised metric labels: {normalised_metric_values}")

    df["value"] = safe_float_series(df["value"])

    if "groups" not in df.columns:
        if "group" in df.columns:
            df["groups"] = df["group"]
        else:
            raise SystemExit("Input needs groups or group column for control/TBI labels.")

    df["group_label"] = df["groups"].map(group_label_from_groups)

    for c in ["age_z", "age2_z", "sex_binary", "MR_update"]:
        if c in df.columns:
            df[c] = safe_float_series(df[c])

    excl = {norm_subject_id(x) for x in args.exclude_subjects}
    if excl:
        before = len(df)
        df = df[~df["subject_id"].isin(excl)].copy()
        print(f"[info] Excluded {before - len(df)} rows for subjects: {sorted(excl)}")

    df = df[df["metric"].isin(metrics)].copy()
    df = df[df["timepoint"].isin(TIMEPOINTS)].copy()
    df = df.dropna(
        subset=[
            "value",
            "subject_id",
            "roi",
            "metric",
            "timepoint",
            "group_label",
        ]
    ).copy()

    if df.empty:
        raise SystemExit(
            "No MD/FW-MD rows remained after filtering. "
            "The input CSV must contain MD and FW-MD ROI means. "
            f"Original metric labels were: {original_metric_values}"
        )

    missing_requested = [
        metric
        for metric in metrics
        if df.loc[df["metric"].eq(metric)].empty
    ]
    if missing_requested:
        raise SystemExit(
            f"Input CSV is missing requested metrics: {missing_requested}. "
            f"Available normalised metrics: {normalised_metric_values}"
        )

    # Correct age covariates before fitting any model.
    df, age_audit, age_mode_used = prepare_age_covariates(df, age_mode=args.age_mode)
    age_audit_path = outdir / "age_covariate_scaling_audit_MD_FWMD.csv"
    age_audit.to_csv(age_audit_path, index=False)
    print(f"[saved] {age_audit_path}")
    print(f"[info] age_mode_used: {age_mode_used}")

    for c in args.covariates:
        if c in df.columns:
            df[c] = safe_float_series(df[c])

    gose = read_gose_lookup(template_root)
    if len(gose):
        # Prevent GOSE_bin_x / GOSE_bin_y suffixes if input CSV already has GOSE columns.
        existing_gose_cols = [
            c for c in df.columns
            if c.upper().startswith("GOSE")
            or c in {"gose_source_timepoint", "gose_source_file"}
        ]
        if existing_gose_cols:
            print(f"[info] Dropping existing GOSE-like columns before merge: {existing_gose_cols}")
            df = df.drop(columns=existing_gose_cols)

        gose_cols = [
            c for c in [
                "subject_id", "GOSE_bin", "GOSE_3months", "GOSE",
                "gose_source_timepoint", "gose_source_file",
                "previousMTBI", "PTA_cat", "GCS"
            ]
            if c in gose.columns
        ]
        df = df.merge(gose[gose_cols], on="subject_id", how="left", validate="many_to_one")
        print(f"[info] GOSE/clinical lookup merged for {gose.subject_id.nunique()} subjects")
    else:
        print("[warning] No GOSE lookup found; continuing without GOSE columns.")

    print("\n[input summary]")
    print(
        df.groupby(["metric", "timepoint"])
        .agg(
            n_rows=("value", "size"),
            n_subjects=("subject_id", "nunique"),
            n_rois=("roi", "nunique"),
        )
        .reset_index()
        .to_string(index=False)
    )

    out_rows = []
    model_rows = []
    warning_rows = []
    control_ref_rows = []

    for metric in metrics:
        metric_df = df[df["metric"].eq(metric)].copy()

        for roi in sorted(metric_df["roi"].dropna().unique()):
            sub_all = metric_df[metric_df["roi"].eq(roi)].copy()

            train = sub_all[
                sub_all["timepoint"].eq(BASELINE_TP)
                & sub_all["group_label"].eq("Control")
            ].copy()

            if len(train) < args.min_baseline_controls:
                warning_rows.append({"metric": metric, "roi": roi, "warning": f"too_few_baseline_controls:{len(train)}"})
                continue

            covs_used, covs_dropped = pick_covariates(train, args.covariates)
            beta, design_cols, resid_sd, n_train, status = fit_ols(train, "value", covs_used)

            model_rows.append({
                "metric": metric,
                "roi": roi,
                "n_baseline_controls": n_train,
                "covariates_requested": "+".join(args.covariates),
                "covariates_used": "+".join(covs_used) if covs_used else "none",
                "covariates_dropped": ";".join(covs_dropped),
                "residual_sd_baseline_controls": resid_sd,
                "status": status,
            })

            if status != "ok":
                warning_rows.append({"metric": metric, "roi": roi, "warning": status})
                continue

            pred_df = sub_all.copy()
            pred_needed = [c for c in design_cols if c != "intercept"]
            pred_df = pred_df.dropna(subset=pred_needed + ["value"]).copy()

            if pred_df.empty:
                warning_rows.append({"metric": metric, "roi": roi, "warning": "no_rows_after_prediction_covariate_drop"})
                continue

            pred_df["predicted_baseline_control_model"] = predict_ols(pred_df, beta, design_cols)
            pred_df["raw_z_baseline_model"] = (pred_df["value"] - pred_df["predicted_baseline_control_model"]) / resid_sd

            for tp in TIMEPOINTS:
                tp_sub = pred_df[pred_df["timepoint"].eq(tp)].copy()
                if tp_sub.empty:
                    continue

                ctrl_raw = safe_float_series(
                    tp_sub.loc[tp_sub["group_label"].eq("Control"), "raw_z_baseline_model"]
                ).dropna()

                if len(ctrl_raw) < args.min_timepoint_controls:
                    ctrl_mean, ctrl_sd = 0.0, 1.0
                    ref_status = f"too_few_controls_for_tp_reference:{len(ctrl_raw)}:used_raw_z"
                else:
                    ctrl_mean = float(ctrl_raw.mean())
                    ctrl_sd = float(ctrl_raw.std(ddof=1))
                    if not np.isfinite(ctrl_sd) or ctrl_sd <= 0:
                        ctrl_sd = 1.0
                        ref_status = "invalid_control_sd:used_raw_z_centered"
                    else:
                        ref_status = "ok"

                control_ref_rows.append({
                    "metric": metric,
                    "roi": roi,
                    "timepoint": tp,
                    "n_controls_reference": len(ctrl_raw),
                    "control_raw_z_mean": ctrl_mean,
                    "control_raw_z_sd": ctrl_sd,
                    "reference_status": ref_status,
                })

                tp_sub["control_raw_z_mean_at_timepoint"] = ctrl_mean
                tp_sub["control_raw_z_sd_at_timepoint"] = ctrl_sd

                # --- Publish normative_z according to --zscore-mode ---------
                # raw           : normative_z = raw_z_baseline_model (Bučková Eq. 7)
                # re-referenced : normative_z = (raw_z - ctrl_mean_tp) / ctrl_sd_tp
                # The diagnostic columns above are written in BOTH modes so
                # drift can be audited at the subject level regardless.
                # ---------------------------------------------------------------
                if args.zscore_mode == "raw":
                    tp_sub["normative_z"] = tp_sub["raw_z_baseline_model"]
                elif args.zscore_mode == "re-referenced":
                    tp_sub["normative_z"] = (tp_sub["raw_z_baseline_model"] - ctrl_mean) / ctrl_sd
                else:
                    raise ValueError(f"Unknown zscore_mode: {args.zscore_mode}")

                tp_sub["zscore_mode_used"] = args.zscore_mode
                tp_sub["normative_reference_status"] = ref_status
                tp_sub["baseline_model_covariates"] = "+".join(covs_used) if covs_used else "intercept_only"
                tp_sub["baseline_model_residual_sd"] = resid_sd
                tp_sub["n_baseline_controls_model"] = n_train
                tp_sub["age_mode_used"] = age_mode_used
                out_rows.append(tp_sub)

    if not out_rows:
        raise SystemExit("No normative Z-score rows created.")

    out = pd.concat(out_rows, ignore_index=True)

    if "timepoint_label" not in out.columns:
        out["timepoint_label"] = out["timepoint"].map({
            "00-admission": "72h",
            "03-months": "3m",
            "12-months": "12m",
        })

    out = out.sort_values(["metric", "timepoint", "roi", "subject_id"]).reset_index(drop=True)

    all_path = outdir / "normative_zscores_MD_FWMD_long.csv"
    out.to_csv(all_path, index=False)
    print(f"\n[saved] {all_path}")

    for metric in metrics:
        sub = out[out["metric"].eq(metric)].copy()
        if len(sub):
            p = outdir / f"normative_zscores_{metric}.csv"
            sub.to_csv(p, index=False)
            print(f"[saved] {p}")

    pd.DataFrame(model_rows).to_csv(outdir / "normative_model_summaries_MD_FWMD.csv", index=False)
    pd.DataFrame(warning_rows).to_csv(outdir / "normative_model_warnings_MD_FWMD.csv", index=False)
    pd.DataFrame(control_ref_rows).to_csv(outdir / "normative_control_reference_by_timepoint_MD_FWMD.csv", index=False)

    summary = (
        out.groupby(["metric", "timepoint"])
        .agg(
            n_rows=("normative_z", "size"),
            n_subjects=("subject_id", "nunique"),
            n_control_subjects=("subject_id", lambda x: out.loc[x.index][out.loc[x.index, "group_label"].eq("Control")]["subject_id"].nunique()),
            n_tbi_subjects=("subject_id", lambda x: out.loc[x.index][out.loc[x.index, "group_label"].eq("TBI")]["subject_id"].nunique()),
            mean_normative_z=("normative_z", "mean"),
            sd_normative_z=("normative_z", "std"),
        )
        .reset_index()
    )
    summary.to_csv(outdir / "normative_zscores_summary_MD_FWMD.csv", index=False)

    print(f"[saved] {outdir / 'normative_model_summaries_MD_FWMD.csv'}")
    print(f"[saved] {outdir / 'normative_model_warnings_MD_FWMD.csv'}")
    print(f"[saved] {outdir / 'normative_control_reference_by_timepoint_MD_FWMD.csv'}")
    print(f"[saved] {outdir / 'normative_zscores_summary_MD_FWMD.csv'}")

    print("\n[output summary]")
    print(summary.to_string(index=False))

    print("\n✅ Done.")


if __name__ == "__main__":
    main()