#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_crosssectional_roi_means_MD_FWMD_from_FA_cohorts_MRupdate.py
==================================================

Extract cross-sectional subject × ROI mean values for MD and FW-MD for
baseline-forward normative modelling by reusing FA cohort files and FA ROI
masks.

This is the MD/FW-MD counterpart of the existing FA/FW-FA/FD extraction
script. It uses the existing ROI-specific cohort CSVs and masks, calls
MRtrix `mrstats`, and writes a separate output directory so the primary
FA/FW-FA/FD inputs are not overwritten.

Metric mapping
--------------
MD:
    Cohort files and images are searched under:
      JHU_voxels_FA_MD

FW-MD:
    Existing FW-FA cohort CSVs and ROI masks are reused under
      JHU_voxels_FWE/voxel_data_roi_fwe_MRupdate
    while participant images are read from
      JHU_voxels_FWE/voxel_data_fwe/MD_fwe

The script recognises common labels and layouts such as:
    MD
    FWMD
    FW-MD
    MD_fwe
    MD-FWE

Expected output
---------------
<template-root>/normative_modelling_crosssectional_inputs_MRupdate_MD_FWMD/
    crosssectional_roi_means_MD_FWMD_long.csv
    crosssectional_roi_means_MD.csv
    crosssectional_roi_means_FWMD.csv
    crosssectional_roi_means_MD_FWMD_summary.csv
    extraction_warnings_MD_FWMD.csv

Example
-------
python build_crosssectional_roi_means_MD_FWMD_from_FA_cohorts_MRupdate.py \
  --template-root /path/to/mTBI_Trondheim \
  --metrics MD FWMD
"""

from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


TIMEPOINTS = ["00-admission", "03-months", "12-months"]
TP_LABELS = {
    "00-admission": "72h",
    "03-months": "3m",
    "12-months": "12m",
}

METRIC_ORDER = ["MD", "FWMD"]
METRIC_ALIASES = {
    "MD": "MD",
    "MEAN DIFFUSIVITY": "MD",
    "MEAN_DIFFUSIVITY": "MD",
    "MEANDIFFUSIVITY": "MD",
    "FWMD": "FWMD",
    "FW-MD": "FWMD",
    "FW_MD": "FWMD",
    "MD_FWE": "FWMD",
    "MD-FWE": "FWMD",
    "MDFWE": "FWMD",
    "FREEWATERMD": "FWMD",
    "FREE-WATER-MD": "FWMD",
    "FREE_WATER_MD": "FWMD",
}

COVARIATE_COLUMNS = [
    "groups",
    "group",
    "age_z",
    "age2_z",
    "sex_binary",
    "MR_update",
    "raw_age_at_scan",
    "raw_age_00admission",
    "raw_age",
    "age",
    "GOSE_bin",
    "GOSE_3months",
    "GOSE_12m_bin",
    "previousMTBI",
    "PTA_cat",
    "GCS",
]


def norm_metric(value) -> str:
    if pd.isna(value):
        return ""
    raw = str(value).strip()
    return {
        str(key).upper(): canonical
        for key, canonical in METRIC_ALIASES.items()
    }.get(raw.upper(), raw)


def norm_subject_id(value) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip()
    text = re.sub(r"^sub[-_]?", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\.(mif|nii|nii\.gz|csv)$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"_(FA|FA_fwe|fwe|FWFA|FAFWE|FD|MD|MD_fwe|MDFWE|FWMD)$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    if text.endswith(".0"):
        text = text[:-2]
    return text


def first_existing_col(
    dataframe: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[str]:
    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate

    lower_lookup = {
        str(column).lower(): column
        for column in dataframe.columns
    }
    for candidate in candidates:
        if candidate.lower() in lower_lookup:
            return lower_lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Missing columns {list(candidates)}. "
            f"Available: {list(dataframe.columns)}"
        )
    return None


def run_mrstats_mean(
    image: Path,
    mask: Optional[Path] = None,
) -> Tuple[float, str]:
    command = ["mrstats", str(image)]
    if mask is not None:
        command += ["-mask", str(mask)]
    command += ["-output", "mean"]

    try:
        process = subprocess.run(
            command,
            check=False,
            text=True,
            capture_output=True,
        )
    except FileNotFoundError:
        return np.nan, "mrstats_not_found"

    if process.returncode != 0:
        message = (
            process.stderr
            or process.stdout
            or ""
        ).strip().replace("\n", " | ")
        return np.nan, f"mrstats_failed:{message[:250]}"

    output = (process.stdout or "").strip()
    numbers = re.findall(
        r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?",
        output,
    )
    if not numbers:
        return np.nan, (
            f"could_not_parse_mrstats_output:{output[:100]}"
        )

    return float(numbers[-1]), ""


def resolve_relative_path(jhu_root: Path, raw_value) -> Path:
    raw = str(raw_value).strip()
    path = Path(raw)

    if path.is_absolute():
        return path

    fod_template_root = jhu_root.parent
    if raw.startswith("JHU_space/"):
        return fod_template_root / raw

    return jhu_root / raw


def unique_paths(paths: Sequence[Path]) -> List[Path]:
    output: List[Path] = []
    seen = set()
    for path in paths:
        key = str(path)
        if key not in seen:
            output.append(path)
            seen.add(key)
    return output


def first_existing_file(paths: Sequence[Path]) -> Optional[Path]:
    for path in paths:
        if path.is_file():
            return path
    return None


def source_path_matches_metric(source_path: Path, metric: str) -> bool:
    """Return True only when a cohort source path appears to be the target metric.

    FW-MD reuses the FW-FA cohort CSVs for participant lists and ROI masks.
    Their source_file column points to FA_fwe images and must therefore not be
    accepted as an FW-MD image merely because the file exists.
    """
    text = str(source_path).lower()
    name = source_path.name.lower()

    if metric == "MD":
        return (
            "md" in name
            and "fwe" not in name
            and "fwmd" not in name
            and "md_fwe" not in text
        )

    if metric == "FWMD":
        return (
            "fwmd" in text
            or "md_fwe" in text
            or "md-fwe" in text
            or ("md" in name and "fwe" in text)
        )

    return False


def image_candidates(
    jhu_root: Path,
    metric: str,
    subject_id: str,
    source_path: Path,
) -> List[Path]:
    """Return candidate MD or FW-MD images.

    `source_path` comes from an FA cohort CSV and is intentionally ignored as
    an image candidate. Only the corresponding MD/FW-MD image is analysed.
    """
    del source_path

    if metric == "MD":
        base = jhu_root / "JHU_voxels_FA_MD"
        candidates = [
            base / "voxel_data" / "MD" / f"{subject_id}_MD.nii.gz",
            base / "voxel_data" / "MD" / f"{subject_id}.nii.gz",
            base / "voxel_data" / "md" / f"{subject_id}_MD.nii.gz",
            base / "voxel_data" / "md" / f"{subject_id}.nii.gz",
            base / "md" / f"{subject_id}.mif",
            base / "md" / f"{subject_id}_MD.mif",
            base / "MD" / f"{subject_id}.mif",
            base / "MD" / f"{subject_id}_MD.mif",
            base / "voxel_data_MD" / f"{subject_id}_MD.nii.gz",
            base / "voxel_data_MD" / f"{subject_id}.nii.gz",
        ]

    elif metric == "FWMD":
        base = jhu_root / "JHU_voxels_FWE"
        candidates = [
            # Confirmed Trondheim baseline layout:
            base / "voxel_data_fwe" / "MD_fwe" / f"{subject_id}_MD.nii.gz",
            base / "voxel_data_fwe" / "MD_fwe" / f"{subject_id}_MD_fwe.nii.gz",
            base / "voxel_data_fwe" / "MD_fwe" / f"{subject_id}.nii.gz",
            base / "voxel_data_fwe" / "md_fwe" / f"{subject_id}_MD.nii.gz",
            base / "voxel_data_fwe" / "md_fwe" / f"{subject_id}_MD_fwe.nii.gz",
            base / "voxel_data_fwe" / "md_fwe" / f"{subject_id}.nii.gz",
            base / "voxel_data_fwe" / "FWMD" / f"{subject_id}_MD.nii.gz",
            base / "voxel_data_fwe" / "FWMD" / f"{subject_id}.nii.gz",
            base / "md_fwe" / f"{subject_id}.mif",
            base / "md_fwe" / f"{subject_id}_MD.mif",
            base / "MD_fwe" / f"{subject_id}.mif",
            base / "MD_fwe" / f"{subject_id}_MD.mif",
            base / "fwmd" / f"{subject_id}.mif",
            base / "FWMD" / f"{subject_id}.mif",
        ]
    else:
        raise ValueError(
            f"Unsupported metric {metric!r}; expected MD or FWMD."
        )

    return unique_paths(candidates)


def cohort_roots_and_patterns(
    jhu_root: Path,
    metric: str,
) -> Tuple[List[Path], List[str]]:
    """Return the FA cohort tree used for both MD and FW-MD.

    MD and FW-MD have the same template geometry as FA and the FA ROI masks.
    Therefore both metrics reuse the MR_update-adjusted FA cohort CSVs, which
    provide participant IDs, covariates, and source_mask_file paths.

    The FA source_file column is never used as the image to analyse.
    """
    if metric not in {"MD", "FWMD"}:
        raise ValueError(metric)

    roots = [
        jhu_root
        / "JHU_voxels_FA_MD"
        / "voxel_data_roi_MRupdate",
    ]
    patterns = [
        "cohort_FA_*_MRupdate.csv",
    ]
    return roots, patterns


def find_cohort_files(
    jhu_root: Path,
    metric: str,
) -> List[Path]:
    """Find the MR_update-adjusted FA cohort CSVs recursively.

    These cohort files are reused for MD and FW-MD because they contain the
    participant list, covariates, and FA-template ROI masks. The metric image
    itself is substituted later.
    """
    roots, patterns = cohort_roots_and_patterns(
        jhu_root,
        metric,
    )

    files: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in patterns:
            files.extend(root.rglob(pattern))

    return unique_paths(sorted(files))


def infer_roi_from_cohort_path(path: Path) -> str:
    return path.parent.name


def design_matrix_candidates(
    template_root: Path,
    timepoint: str,
) -> List[Path]:
    tag_map = {
        "00-admission": [
            "00admission",
            "00-admission",
            "00_admission",
        ],
        "03-months": [
            "03months",
            "03-months",
            "03_months",
        ],
        "12-months": [
            "12months",
            "12-months",
            "12_months",
        ],
    }

    base = (
        template_root
        / timepoint
        / "template_space"
        / "fod_template"
    )

    candidates: List[Path] = []
    for tag in tag_map[timepoint]:
        candidates += [
            base
            / (
                f"design_matrix_{tag}_modelarray_excluded_FA_v2_"
                "clinical_GCS_mapped.csv"
            ),
            base
            / (
                f"design_matrix_{tag}_modelarray_exluded_FA_v2_"
                "clinical.csv"
            ),
            base
            / (
                f"design_matrix_{tag}_modelarray_excluded_FA_v2_"
                "clinical.csv"
            ),
            base
            / (
                f"design_matrix_{tag}_modelarray_exluded_FA_v2_"
                "with_GOSE_bin.csv"
            ),
            base
            / (
                f"design_matrix_{tag}_modelarray_excluded_FA_v2_"
                "with_GOSE_bin.csv"
            ),
            base
            / f"design_matrix_{tag}_modelarray_exluded_FA_v2.csv",
            base
            / f"design_matrix_{tag}_modelarray_excluded_FA_v2.csv",
        ]

    return unique_paths(candidates)


def load_design_lookup(
    template_root: Path,
    timepoint: str,
) -> Dict[str, Dict]:
    path = first_existing_file(
        design_matrix_candidates(template_root, timepoint)
    )
    if path is None:
        return {}

    try:
        design = pd.read_csv(path)
    except Exception:
        return {}

    design.columns = [
        str(column).strip()
        for column in design.columns
    ]

    subject_column = first_existing_col(
        design,
        ["subject_id", "subject", "participant_id", "id"],
        required=False,
    )
    if subject_column is None:
        source_column = first_existing_col(
            design,
            ["source_file", "filename", "file"],
            required=False,
        )
        if source_column is None:
            return {}
        design["subject_id"] = design[source_column].map(
            lambda value: norm_subject_id(
                Path(str(value)).stem
            )
        )
    else:
        design["subject_id"] = design[subject_column].map(
            norm_subject_id
        )

    keep = [
        column
        for column in COVARIATE_COLUMNS
        if column in design.columns
    ]
    if not keep:
        return {}

    design = design[
        ["subject_id"] + keep
    ].drop_duplicates("subject_id")

    return design.set_index("subject_id")[keep].to_dict("index")


def nonmissing_value(primary, fallback=np.nan):
    if pd.notna(primary):
        return primary
    return fallback


def extract_metric(
    template_root: Path,
    timepoint: str,
    metric: str,
    rows: List[Dict],
    warning_rows: List[Dict],
    limit_subjects: Optional[int],
    progress_every: int,
) -> None:
    jhu_root = (
        template_root
        / timepoint
        / "template_space"
        / "fod_template"
        / "JHU_space"
    )

    cohort_files = find_cohort_files(jhu_root, metric)
    print(
        f"[info] {timepoint} {metric}: "
        f"FA cohort files found={len(cohort_files)}",
        flush=True,
    )

    if not cohort_files:
        roots, patterns = cohort_roots_and_patterns(
            jhu_root,
            metric,
        )
        warning_rows.append(
            {
                "timepoint": timepoint,
                "metric": metric,
                "roi": "",
                "subject_id": "",
                "file": "",
                "warning": "no_cohort_files_found",
                "details": (
                    "roots="
                    + ";".join(str(root) for root in roots)
                    + " | patterns="
                    + ";".join(patterns)
                ),
            }
        )
        return

    total_expected = 0
    for cohort_file in cohort_files:
        try:
            total_expected += max(
                0,
                sum(1 for _ in open(cohort_file)) - 1,
            )
        except Exception:
            pass

    if limit_subjects is not None:
        total_expected = min(
            total_expected,
            len(cohort_files) * limit_subjects,
        )

    covariate_lookup = load_design_lookup(
        template_root,
        timepoint,
    )

    attempted = 0
    ok_count = 0
    warning_count = 0
    start_time = time.time()

    for cohort_file in cohort_files:
        roi = infer_roi_from_cohort_path(cohort_file)

        try:
            cohort = pd.read_csv(cohort_file)
        except Exception as error:
            warning_rows.append(
                {
                    "timepoint": timepoint,
                    "metric": metric,
                    "roi": roi,
                    "subject_id": "",
                    "file": str(cohort_file),
                    "warning": f"could_not_read_csv:{error}",
                    "details": "",
                }
            )
            warning_count += 1
            continue

        cohort.columns = [
            str(column).strip()
            for column in cohort.columns
        ]

        subject_column = first_existing_col(
            cohort,
            ["subject_id", "subject", "participant_id", "id"],
            required=False,
        )
        source_column = first_existing_col(
            cohort,
            ["source_file", "image", "file"],
            required=True,
        )
        mask_column = first_existing_col(
            cohort,
            ["source_mask_file", "mask_file", "mask"],
            required=True,
        )

        if subject_column is None:
            cohort["subject_id"] = cohort[source_column].map(
                lambda value: norm_subject_id(
                    Path(str(value)).stem
                )
            )
        else:
            cohort["subject_id"] = cohort[subject_column].map(
                norm_subject_id
            )

        if limit_subjects is not None:
            cohort = cohort.head(limit_subjects).copy()

        for _, cohort_row in cohort.iterrows():
            subject_id = norm_subject_id(
                cohort_row["subject_id"]
            )
            attempted += 1

            if (
                progress_every
                and attempted % progress_every == 0
            ):
                elapsed = time.time() - start_time
                rate = attempted / elapsed if elapsed > 0 else 0
                percent = (
                    100 * attempted / total_expected
                    if total_expected
                    else 0
                )
                eta = (
                    (total_expected - attempted) / rate
                    if rate > 0 and total_expected
                    else float("nan")
                )
                eta_text = (
                    f"{eta / 60:.1f} min"
                    if np.isfinite(eta)
                    else "NA"
                )
                print(
                    f"[progress] {timepoint} {metric}: "
                    f"attempted={attempted}/{total_expected} "
                    f"({percent:.1f}%), ok={ok_count}, "
                    f"warnings={warning_count}, "
                    f"rate={rate:.1f}/s, ETA={eta_text}",
                    flush=True,
                )

            source_path = resolve_relative_path(
                jhu_root,
                cohort_row[source_column],
            )
            mask_path = resolve_relative_path(
                jhu_root,
                cohort_row[mask_column],
            )

            image_path = first_existing_file(
                image_candidates(
                    jhu_root,
                    metric,
                    subject_id,
                    source_path,
                )
            )

            if image_path is None:
                warning_rows.append(
                    {
                        "timepoint": timepoint,
                        "metric": metric,
                        "roi": roi,
                        "subject_id": subject_id,
                        "file": str(source_path),
                        "warning": (
                            "image_not_found_candidates_failed"
                        ),
                        "details": ";".join(
                            str(path)
                            for path in image_candidates(
                                jhu_root,
                                metric,
                                subject_id,
                                source_path,
                            )
                        ),
                    }
                )
                warning_count += 1
                continue

            if not mask_path.is_file():
                warning_rows.append(
                    {
                        "timepoint": timepoint,
                        "metric": metric,
                        "roi": roi,
                        "subject_id": subject_id,
                        "file": str(mask_path),
                        "warning": "mask_not_found",
                        "details": "",
                    }
                )
                warning_count += 1
                continue

            value, warning = run_mrstats_mean(
                image_path,
                mask=mask_path,
            )
            if warning:
                warning_rows.append(
                    {
                        "timepoint": timepoint,
                        "metric": metric,
                        "roi": roi,
                        "subject_id": subject_id,
                        "file": str(image_path),
                        "warning": warning,
                        "details": "",
                    }
                )
                warning_count += 1
                continue

            lookup = covariate_lookup.get(subject_id, {})

            output_row = {
                "subject_id": subject_id,
                "timepoint": timepoint,
                "timepoint_label": TP_LABELS.get(
                    timepoint,
                    timepoint,
                ),
                "roi": roi,
                "metric": metric,
                "value": value,
                "source_file": str(image_path),
                "source_mask_file": str(mask_path),
                "cohort_csv": str(cohort_file),
            }

            for column in COVARIATE_COLUMNS:
                cohort_value = (
                    cohort_row.get(column, np.nan)
                    if column in cohort.columns
                    else np.nan
                )
                lookup_value = lookup.get(column, np.nan)
                output_row[column] = nonmissing_value(
                    cohort_value,
                    lookup_value,
                )

            # Ensure one canonical groups column.
            if pd.isna(output_row.get("groups", np.nan)):
                output_row["groups"] = output_row.get(
                    "group",
                    np.nan,
                )

            rows.append(output_row)
            ok_count += 1

    elapsed = time.time() - start_time
    print(
        f"[done] {timepoint} {metric}: "
        f"attempted={attempted}, ok={ok_count}, "
        f"warnings={warning_count}, "
        f"elapsed={elapsed / 60:.1f} min",
        flush=True,
    )


def write_outputs(
    rows: List[Dict],
    warning_rows: List[Dict],
    outdir: Path,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    warnings = pd.DataFrame(warning_rows)
    warning_path = (
        outdir / "extraction_warnings_MD_FWMD.csv"
    )
    warnings.to_csv(warning_path, index=False)
    print(f"[saved] {warning_path}")

    data = pd.DataFrame(rows)
    if data.empty:
        print("\n[ERROR] No MD/FW-MD rows were extracted.")
        if not warnings.empty:
            print(
                warnings["warning"]
                .value_counts(dropna=False)
                .head(20)
                .to_string()
            )
        raise SystemExit(1)

    numeric_columns = [
        "value",
        "groups",
        "age_z",
        "age2_z",
        "sex_binary",
        "MR_update",
        "raw_age_at_scan",
        "raw_age_00admission",
        "raw_age",
        "age",
        "GOSE_bin",
        "GOSE_3months",
        "GOSE_12m_bin",
        "previousMTBI",
        "PTA_cat",
        "GCS",
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce",
            )

    data["subject_id"] = data["subject_id"].map(
        norm_subject_id
    )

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
            "Extracted rows are not unique by participant, time point, "
            f"metric and ROI. Examples: {examples}"
        )

    data = data.sort_values(
        ["metric", "timepoint", "roi", "subject_id"]
    ).reset_index(drop=True)

    combined_path = (
        outdir / "crosssectional_roi_means_MD_FWMD_long.csv"
    )
    data.to_csv(combined_path, index=False)
    print(f"[saved] {combined_path}")

    for metric in METRIC_ORDER:
        subset = data.loc[
            data["metric"].eq(metric)
        ].copy()
        if subset.empty:
            continue
        metric_path = (
            outdir / f"crosssectional_roi_means_{metric}.csv"
        )
        subset.to_csv(metric_path, index=False)
        print(f"[saved] {metric_path}")

    summary = (
        data.groupby(["metric", "timepoint"])
        .agg(
            n_rows=("value", "size"),
            n_subjects=("subject_id", "nunique"),
            n_rois=("roi", "nunique"),
            mean_value=("value", "mean"),
            sd_value=("value", "std"),
        )
        .reset_index()
    )

    summary_path = (
        outdir
        / "crosssectional_roi_means_MD_FWMD_summary.csv"
    )
    summary.to_csv(summary_path, index=False)
    print(f"[saved] {summary_path}")

    print("\n[summary]")
    print(summary.to_string(index=False))

    if not warnings.empty:
        print(
            f"\n[warning] {len(warnings)} extraction warnings "
            f"were saved to {warning_path}"
        )
        print(
            warnings["warning"]
            .value_counts(dropna=False)
            .head(20)
            .to_string()
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--template-root",
        default=(
            "/path/to/"
            "mTBI_Trondheim"
        ),
    )
    parser.add_argument("--outdir", default=None)
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=METRIC_ORDER,
    )
    parser.add_argument(
        "--timepoints",
        nargs="+",
        default=TIMEPOINTS,
        choices=TIMEPOINTS,
    )
    parser.add_argument(
        "--limit-subjects",
        type=int,
        default=None,
        help="Debug only: limit participants per ROI.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Only report cohort-file counts and example paths; do not run "
            "mrstats or write ROI-mean outputs."
        ),
    )
    args = parser.parse_args()

    template_root = Path(args.template_root)
    outdir = (
        Path(args.outdir)
        if args.outdir
        else (
            template_root
            / (
                "normative_modelling_crosssectional_inputs_"
                "MRupdate_MD_FWMD"
            )
        )
    )

    metrics = [norm_metric(metric) for metric in args.metrics]
    unsupported = sorted(
        set(metrics).difference(METRIC_ORDER)
    )
    if unsupported:
        raise ValueError(
            "This script accepts only MD and FWMD. "
            f"Unsupported metrics: {unsupported}"
        )

    print(
        "=== Build MD/FW-MD cross-sectional ROI means ===",
        flush=True,
    )
    print(f"template_root : {template_root}")
    print(f"outdir        : {outdir}")
    print(f"metrics       : {metrics}")
    print(f"timepoints    : {args.timepoints}")
    print(
        "================================================",
        flush=True,
    )

    if args.preflight_only:
        all_ok = True
        for timepoint in args.timepoints:
            jhu_root = (
                template_root
                / timepoint
                / "template_space"
                / "fod_template"
                / "JHU_space"
            )
            for metric in metrics:
                cohort_files = find_cohort_files(jhu_root, metric)
                print(
                    f"[preflight] {timepoint} {metric}: "
                    f"FA cohort files found={len(cohort_files)}"
                )
                for example in cohort_files[:3]:
                    print(f"  cohort: {example}")
                if not cohort_files:
                    all_ok = False
                    continue

                # Verify the first usable participant image and mask.
                verified = False
                for cohort_file in cohort_files:
                    try:
                        cohort = pd.read_csv(cohort_file)
                    except Exception:
                        continue

                    subject_column = first_existing_col(
                        cohort,
                        ["subject_id", "subject", "participant_id", "id"],
                        required=False,
                    )
                    source_column = first_existing_col(
                        cohort,
                        ["source_file", "image", "file"],
                        required=False,
                    )
                    mask_column = first_existing_col(
                        cohort,
                        ["source_mask_file", "mask_file", "mask"],
                        required=False,
                    )
                    if source_column is None or mask_column is None or cohort.empty:
                        continue

                    row = cohort.iloc[0]
                    if subject_column is None:
                        subject_id = norm_subject_id(
                            Path(str(row[source_column])).stem
                        )
                    else:
                        subject_id = norm_subject_id(row[subject_column])

                    source_path = resolve_relative_path(
                        jhu_root,
                        row[source_column],
                    )
                    mask_path = resolve_relative_path(
                        jhu_root,
                        row[mask_column],
                    )
                    image_path = first_existing_file(
                        image_candidates(
                            jhu_root,
                            metric,
                            subject_id,
                            source_path,
                        )
                    )

                    print(f"  participant: {subject_id}")
                    print(f"  image:       {image_path}")
                    print(f"  mask:        {mask_path}")

                    if image_path is not None and mask_path.is_file():
                        verified = True
                        break

                if not verified:
                    print(
                        "  [preflight error] Could not verify a matching "
                        "metric image and ROI mask."
                    )
                    all_ok = False
        if not all_ok:
            raise SystemExit(
                "Preflight failed: at least one requested metric/time point "
                "has no cohort files."
            )
        print("[preflight] all requested cohort sets were found")
        return

    rows: List[Dict] = []
    warning_rows: List[Dict] = []

    for timepoint in args.timepoints:
        for metric in metrics:
            extract_metric(
                template_root=template_root,
                timepoint=timepoint,
                metric=metric,
                rows=rows,
                warning_rows=warning_rows,
                limit_subjects=args.limit_subjects,
                progress_every=args.progress_every,
            )

    write_outputs(rows, warning_rows, outdir)
    print("\n✅ Done.")


if __name__ == "__main__":
    main()
