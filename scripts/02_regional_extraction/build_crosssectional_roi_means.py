#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_crosssectional_roi_means_MRupdate_v2.py
=============================================

Robust all-subject cross-sectional subject × ROI mean extraction for
normative modelling.

Fixes relative-path issues from v1:
  - cohort CSVs can point to older voxel_data/*.nii.gz paths
  - actual subject images may instead be in:
      JHU_voxels_FA_MD/fa/<subject>.mif
      JHU_voxels_FWE/fa_fwe/<subject>.mif or similar
  - warnings are saved even if no rows are extracted

Outputs:
  <template-root>/normative_modelling_crosssectional_inputs_MRupdate/
    crosssectional_roi_means_all_metrics_long.csv
    crosssectional_roi_means_FA.csv
    crosssectional_roi_means_FWFA.csv
    crosssectional_roi_means_FD.csv
    crosssectional_roi_means_summary.csv
    extraction_warnings.csv

Run:
  python build_crosssectional_roi_means.py \
    --template-root /path/to/mTBI_Trondheim \
    --metrics FA FWFA FD
"""

from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


TIMEPOINTS = ["00-admission", "03-months", "12-months"]
TP_LABELS = {"00-admission": "72h", "03-months": "3m", "12-months": "12m"}

METRIC_ALIASES = {
    "FA": "FA",
    "FWFA": "FWFA",
    "FW-FA": "FWFA",
    "FA_fwe": "FWFA",
    "FD": "FD",
}


def norm_subject_id(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = re.sub(r"^sub[-_]?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.(mif|nii|nii\.gz|csv)$", "", s, flags=re.IGNORECASE)
    # handle source names like 1001_FA or 1001_FA_fwe
    s = re.sub(r"_(FA|FA_fwe|fwe|FWFA|fd)$", "", s, flags=re.IGNORECASE)
    return s


def first_existing_col(df: pd.DataFrame, candidates: Iterable[str], required=True) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    if required:
        raise ValueError(f"Missing columns {list(candidates)}. Available: {list(df.columns)}")
    return None


def run_mrstats_mean(image: Path, mask: Optional[Path] = None) -> Tuple[float, str]:
    cmd = ["mrstats", str(image)]
    if mask is not None:
        cmd += ["-mask", str(mask)]
    cmd += ["-output", "mean"]

    try:
        p = subprocess.run(cmd, check=False, text=True, capture_output=True)
    except FileNotFoundError:
        return np.nan, "mrstats_not_found"

    if p.returncode != 0:
        msg = (p.stderr or p.stdout or "").strip().replace("\n", " | ")
        return np.nan, f"mrstats_failed:{msg[:250]}"

    txt = (p.stdout or "").strip()
    nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", txt)
    if not nums:
        return np.nan, f"could_not_parse_mrstats_output:{txt[:100]}"
    return float(nums[-1]), ""


def resolve_relative_path(jhu_root: Path, p: str) -> Path:
    raw = str(p).strip()
    path = Path(raw)
    if path.is_absolute():
        return path

    fod_template_root = jhu_root.parent

    if raw.startswith("JHU_space/"):
        return fod_template_root / raw

    return jhu_root / raw


def find_existing_image_from_candidates(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.is_file():
            return p
    return None


def voxel_image_candidates(jhu_root: Path, metric: str, subject_id: str, source_path: Path) -> List[Path]:
    """
    Fallback candidate image paths.

    FA actual files confirmed:
      JHU_voxels_FA_MD/fa/<subject>.mif

    FWFA may vary; include common alternatives and the cohort source path first.
    """
    cands = [source_path]

    if metric == "FA":
        base = jhu_root / "JHU_voxels_FA_MD"
        cands += [
            base / "fa" / f"{subject_id}.mif",
            base / "fa" / f"{subject_id}_FA.mif",
            base / "voxel_data" / "FA" / f"{subject_id}_FA.nii.gz",
            base / "voxel_data" / "FA" / f"{subject_id}.nii.gz",
            base / "voxel_data" / "fa" / f"{subject_id}_FA.nii.gz",
            base / "voxel_data" / "fa" / f"{subject_id}.nii.gz",
        ]

    elif metric == "FWFA":
        base = jhu_root / "JHU_voxels_FWE"
        cands += [
            # Actual pattern in cohort CSVs:
            # source_file = voxel_data_fwe/FA_fwe/<subject>_FA.nii.gz
            base / "voxel_data_fwe" / "FA_fwe" / f"{subject_id}_FA.nii.gz",
            base / "voxel_data_fwe" / "FA_fwe" / f"{subject_id}_FA_fwe.nii.gz",
            base / "voxel_data_fwe" / "FA_fwe" / f"{subject_id}.nii.gz",
            base / "voxel_data_fwe" / "fa_fwe" / f"{subject_id}_FA.nii.gz",
            base / "voxel_data_fwe" / "fa_fwe" / f"{subject_id}_FA_fwe.nii.gz",
            base / "voxel_data_fwe" / "fa_fwe" / f"{subject_id}.nii.gz",

            # Other possible layouts:
            base / "fa_fwe" / f"{subject_id}.mif",
            base / "FA_fwe" / f"{subject_id}.mif",
            base / "fwfa" / f"{subject_id}.mif",
            base / "fwe" / f"{subject_id}.mif",
            base / "voxel_data" / "FA_fwe" / f"{subject_id}_FA.nii.gz",
            base / "voxel_data" / "FA_fwe" / f"{subject_id}_FA_fwe.nii.gz",
            base / "voxel_data" / "FA_fwe" / f"{subject_id}.nii.gz",
            base / "voxel_data" / "fa_fwe" / f"{subject_id}_FA.nii.gz",
            base / "voxel_data" / "fa_fwe" / f"{subject_id}_FA_fwe.nii.gz",
            base / "voxel_data" / "fa_fwe" / f"{subject_id}.nii.gz",
        ]

    # de-duplicate preserving order
    out = []
    seen = set()
    for p in cands:
        s = str(p)
        if s not in seen:
            out.append(p)
            seen.add(s)
    return out


def infer_roi_from_cohort_path(path: Path) -> str:
    return path.parent.name


def load_design_lookup(template_root: Path, tp: str) -> pd.DataFrame:
    tag_map = {
        "00-admission": ["00admission", "00-admission", "00_admission"],
        "03-months": ["03months", "03-months", "03_months"],
        "12-months": ["12months", "12-months", "12_months"],
    }
    base = template_root / tp / "template_space" / "fod_template"
    candidates = []
    for tag in tag_map[tp]:
        candidates += [
            base / f"design_matrix_{tag}_modelarray_exluded_FA_v2_with_GOSE_bin.csv",
            base / f"design_matrix_{tag}_modelarray_excluded_FA_v2_with_GOSE_bin.csv",
            base / f"design_matrix_{tag}_modelarray_exluded_FA_v2.csv",
            base / f"design_matrix_{tag}_modelarray_excluded_FA_v2.csv",
        ]

    for p in candidates:
        if p.is_file():
            df = pd.read_csv(p)
            sid_col = first_existing_col(df, ["subject_id", "subject", "participant_id", "id"], required=False)
            if sid_col is None:
                src_col = first_existing_col(df, ["source_file", "filename", "file"], required=False)
                if src_col is None:
                    return pd.DataFrame()
                df["subject_id"] = df[src_col].map(lambda x: norm_subject_id(Path(str(x)).stem))
            else:
                df["subject_id"] = df[sid_col].map(norm_subject_id)
            return df
    return pd.DataFrame()


def extract_voxel_metric_from_cohort(
    template_root: Path,
    tp: str,
    metric: str,
    rows: List[Dict],
    warnings_rows: List[Dict],
    limit_subjects: Optional[int] = None,
    progress_every: int = 500,
) -> None:
    jhu_root = template_root / tp / "template_space" / "fod_template" / "JHU_space"

    if metric == "FA":
        cohort_root = jhu_root / "JHU_voxels_FA_MD" / "voxel_data_roi_MRupdate"
        pattern = "cohort_FA_*_MRupdate.csv"
    elif metric == "FWFA":
        cohort_root = jhu_root / "JHU_voxels_FWE" / "voxel_data_roi_fwe_MRupdate"
        pattern = "cohort_FA_fwe_*_MRupdate.csv"
    else:
        raise ValueError(metric)

    cohort_files = sorted(cohort_root.glob(f"*/{pattern}"))
    print(f"[info] {tp} {metric}: cohort files found = {len(cohort_files)}", flush=True)

    # Estimate workload from cohort CSV row counts.
    total_expected = 0
    for _cf in cohort_files:
        try:
            total_expected += max(0, sum(1 for _ in open(_cf)) - 1)
        except Exception:
            pass
    if limit_subjects is not None:
        total_expected = min(total_expected, len(cohort_files) * limit_subjects)

    start_time = time.time()
    attempted = 0
    ok_count = 0
    warn_count = 0

    for cf in cohort_files:
        roi = infer_roi_from_cohort_path(cf)

        try:
            df = pd.read_csv(cf)
        except Exception as e:
            warnings_rows.append({"timepoint": tp, "metric": metric, "roi": roi, "subject_id": "", "file": str(cf), "warning": f"could_not_read_csv:{e}"})
            continue

        sid_col = first_existing_col(df, ["subject_id", "subject", "participant_id", "id"], required=False)
        src_col = first_existing_col(df, ["source_file", "image", "file"], required=True)
        mask_col = first_existing_col(df, ["source_mask_file", "mask_file", "mask"], required=True)

        if sid_col is None:
            df["subject_id"] = df[src_col].map(lambda x: norm_subject_id(Path(str(x)).stem))
        else:
            df["subject_id"] = df[sid_col].map(norm_subject_id)

        if limit_subjects is not None:
            df = df.head(limit_subjects).copy()

        for _, row in df.iterrows():
            subject_id = norm_subject_id(row["subject_id"])

            attempted += 1
            if progress_every and attempted % progress_every == 0:
                elapsed = time.time() - start_time
                rate = attempted / elapsed if elapsed > 0 else 0
                pct = (100 * attempted / total_expected) if total_expected else 0
                eta = (total_expected - attempted) / rate if rate > 0 and total_expected else float("nan")
                eta_txt = f"{eta/60:.1f} min" if np.isfinite(eta) else "NA"
                print(
                    f"[progress] {tp} {metric}: attempted {attempted}/{total_expected} "
                    f"({pct:.1f}%), ok={ok_count}, warnings={warn_count}, "
                    f"rate={rate:.1f}/s, ETA={eta_txt}",
                    flush=True,
                )

            src_path = resolve_relative_path(jhu_root, row[src_col])
            mask = resolve_relative_path(jhu_root, row[mask_col])

            image = find_existing_image_from_candidates(voxel_image_candidates(jhu_root, metric, subject_id, src_path))

            if image is None:
                warnings_rows.append({
                    "timepoint": tp, "metric": metric, "roi": roi,
                    "subject_id": subject_id,
                    "file": str(src_path),
                    "warning": "image_not_found_candidates_failed",
                })
                warn_count += 1
                continue

            if not mask.is_file():
                warnings_rows.append({
                    "timepoint": tp, "metric": metric, "roi": roi,
                    "subject_id": subject_id,
                    "file": str(mask),
                    "warning": "mask_not_found",
                })
                warn_count += 1
                continue

            value, warn = run_mrstats_mean(image, mask=mask)
            if warn:
                warnings_rows.append({
                    "timepoint": tp, "metric": metric, "roi": roi,
                    "subject_id": subject_id, "file": str(image), "warning": warn,
                })
                warn_count += 1
                continue

            rows.append({
                "subject_id": subject_id,
                "timepoint": tp,
                "timepoint_label": TP_LABELS.get(tp, tp),
                "roi": roi,
                "metric": metric,
                "value": value,
                "groups": row.get("groups", np.nan),
                "age_z": row.get("age_z", np.nan),
                "age2_z": row.get("age2_z", np.nan),
                "sex_binary": row.get("sex_binary", np.nan),
                "MR_update": row.get("MR_update", np.nan),
                "source_file": str(image),
                "source_mask_file": str(mask),
                "cohort_csv": str(cf),
            })
            ok_count += 1

    elapsed = time.time() - start_time
    print(
        f"[done] {tp} {metric}: attempted={attempted}, ok={ok_count}, "
        f"warnings={warn_count}, elapsed={elapsed/60:.1f} min",
        flush=True,
    )


def extract_fd_metric(
    template_root: Path,
    tp: str,
    rows: List[Dict],
    warnings_rows: List[Dict],
    limit_subjects: Optional[int] = None,
    progress_every: int = 500,
) -> None:
    jhu_root = template_root / tp / "template_space" / "fod_template" / "JHU_space"
    fd_root = jhu_root / "JHU_fixels_raw_FAreg"

    roi_dirs = sorted([p for p in fd_root.iterdir() if p.is_dir()]) if fd_root.is_dir() else []
    print(f"[info] {tp} FD: ROI dirs found = {len(roi_dirs)}", flush=True)

    total_expected = 0
    for _roi_dir in roi_dirs:
        _fd_dir = _roi_dir / "fd_sm_sifted"
        if _fd_dir.is_dir():
            n_files = len(list(_fd_dir.glob("*.mif")))
            total_expected += min(n_files, limit_subjects) if limit_subjects is not None else n_files

    start_time = time.time()
    attempted = 0
    ok_count = 0
    warn_count = 0

    design = load_design_lookup(template_root, tp)
    cov_lookup = {}
    if not design.empty:
        design["subject_id"] = design["subject_id"].map(norm_subject_id)
        keep_cols = [c for c in ["groups", "group", "age_z", "age2_z", "sex_binary", "MR_update", "GOSE_bin", "GOSE_3months"] if c in design.columns]
        cov_lookup = design.set_index("subject_id")[keep_cols].to_dict("index")

    for roi_dir in roi_dirs:
        roi = roi_dir.name
        fd_dir = roi_dir / "fd_sm_sifted"
        if not fd_dir.is_dir():
            continue

        files = sorted(fd_dir.glob("*.mif"))
        if limit_subjects is not None:
            files = files[:limit_subjects]

        for f in files:
            if f.name in {"index.mif", "directions.mif"}:
                continue

            subject_id = norm_subject_id(f.stem)

            attempted += 1
            if progress_every and attempted % progress_every == 0:
                elapsed = time.time() - start_time
                rate = attempted / elapsed if elapsed > 0 else 0
                pct = (100 * attempted / total_expected) if total_expected else 0
                eta = (total_expected - attempted) / rate if rate > 0 and total_expected else float("nan")
                eta_txt = f"{eta/60:.1f} min" if np.isfinite(eta) else "NA"
                print(
                    f"[progress] {tp} FD: attempted {attempted}/{total_expected} "
                    f"({pct:.1f}%), ok={ok_count}, warnings={warn_count}, "
                    f"rate={rate:.1f}/s, ETA={eta_txt}",
                    flush=True,
                )

            value, warn = run_mrstats_mean(f, mask=None)

            if warn:
                warnings_rows.append({"timepoint": tp, "metric": "FD", "roi": roi, "subject_id": subject_id, "file": str(f), "warning": warn})
                warn_count += 1
                continue

            cov = cov_lookup.get(subject_id, {})
            groups = cov.get("groups", cov.get("group", np.nan))

            rows.append({
                "subject_id": subject_id,
                "timepoint": tp,
                "timepoint_label": TP_LABELS.get(tp, tp),
                "roi": roi,
                "metric": "FD",
                "value": value,
                "groups": groups,
                "age_z": cov.get("age_z", np.nan),
                "age2_z": cov.get("age2_z", np.nan),
                "sex_binary": cov.get("sex_binary", np.nan),
                "MR_update": cov.get("MR_update", np.nan),
                "source_file": str(f),
                "source_mask_file": "",
                "cohort_csv": "",
            })
            ok_count += 1

    elapsed = time.time() - start_time
    print(
        f"[done] {tp} FD: attempted={attempted}, ok={ok_count}, "
        f"warnings={warn_count}, elapsed={elapsed/60:.1f} min",
        flush=True,
    )


def write_outputs(rows: List[Dict], warnings_rows: List[Dict], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    warn = pd.DataFrame(warnings_rows)
    warn_path = outdir / "extraction_warnings.csv"
    warn.to_csv(warn_path, index=False)
    print(f"[saved] {warn_path}")

    df = pd.DataFrame(rows)
    if df.empty:
        print("\n[ERROR] No rows extracted.")
        if len(warn):
            print(f"[info] Warnings were saved to: {warn_path}")
            print(warn["warning"].value_counts(dropna=False).head(20).to_string())
        raise SystemExit(1)

    for c in ["value", "groups", "age_z", "age2_z", "sex_binary", "MR_update"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["subject_id"] = df["subject_id"].map(norm_subject_id)
    df = df.sort_values(["metric", "timepoint", "roi", "subject_id"]).reset_index(drop=True)

    all_path = outdir / "crosssectional_roi_means_all_metrics_long.csv"
    df.to_csv(all_path, index=False)
    print(f"[saved] {all_path}")

    for metric, tag in [("FA", "FA"), ("FWFA", "FWFA"), ("FD", "FD")]:
        sub = df[df["metric"].eq(metric)].copy()
        if len(sub):
            p = outdir / f"crosssectional_roi_means_{tag}.csv"
            sub.to_csv(p, index=False)
            print(f"[saved] {p}")

    summary = (
        df.groupby(["metric", "timepoint"])
        .agg(
            n_rows=("value", "size"),
            n_subjects=("subject_id", "nunique"),
            n_rois=("roi", "nunique"),
            mean_value=("value", "mean"),
            sd_value=("value", "std"),
        )
        .reset_index()
    )
    summary_path = outdir / "crosssectional_roi_means_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"[saved] {summary_path}")

    print("\n[summary]")
    print(summary.to_string(index=False))

    if len(warn):
        print(f"\n[warning] There were {len(warn)} extraction warnings. Check:")
        print(warn_path)
        print(warn["warning"].value_counts(dropna=False).head(20).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-root", default="/path/to/mTBI_Trondheim")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--metrics", nargs="+", default=["FA", "FWFA", "FD"])
    ap.add_argument("--timepoints", nargs="+", default=TIMEPOINTS, choices=TIMEPOINTS)
    ap.add_argument("--limit-subjects", type=int, default=None, help="Debug only: limit subjects per ROI.")
    ap.add_argument("--progress-every", type=int, default=500, help="Print progress every N successful/attempted extractions.")
    args = ap.parse_args()

    template_root = Path(args.template_root)
    outdir = Path(args.outdir) if args.outdir else template_root / "normative_modelling_crosssectional_inputs_MRupdate"

    metrics = []
    for m in args.metrics:
        if m not in METRIC_ALIASES:
            raise ValueError(f"Unknown metric {m}; use FA FWFA FD")
        metrics.append(METRIC_ALIASES[m])

    print("=== Build cross-sectional ROI means v4 with progress ===", flush=True)
    print(f"template_root : {template_root}")
    print(f"outdir        : {outdir}")
    print(f"metrics       : {metrics}")
    print(f"timepoints    : {args.timepoints}")
    print("=========================================", flush=True)

    rows: List[Dict] = []
    warnings_rows: List[Dict] = []

    for tp in args.timepoints:
        for metric in metrics:
            if metric in {"FA", "FWFA"}:
                extract_voxel_metric_from_cohort(template_root, tp, metric, rows, warnings_rows, args.limit_subjects, args.progress_every)
            elif metric == "FD":
                extract_fd_metric(template_root, tp, rows, warnings_rows, args.limit_subjects, args.progress_every)

    write_outputs(rows, warnings_rows, outdir)
    print("\n✅ Done.")


if __name__ == "__main__":
    main()
