r"""
FIXED version of make_overlay_maps_from_roi_results.py  (v3)

Key fixes:
  1. Dissociation computed on |d| maps (absolute), not signed d.
  2. Added --jhu-labels flag for reliable label-index painting
     (same approach as original create_glass_brains.py).
  3. Falls back to per-ROI mask method only if --jhu-labels not given.

Usage (RECOMMENDED — label-based, matches old pipeline):

  python make_overlay_maps_from_roi_results.py \
    --tp 00-admission --method roi_fill \
    --jhu-labels /path/to/mTBI_Trondheim/JHU_labels_in_FAtemplate.nii.gz

  python make_overlay_maps_v3.py \
    --tp 03-months --method roi_fill \
    --jhu-labels /path/to/mTBI_Trondheim/JHU_labels_in_FAtemplate.nii.gz

  python make_overlay_maps_v3.py \
    --tp 12-months --method roi_fill \
    --jhu-labels /path/to/mTBI_Trondheim/JHU_labels_in_FAtemplate.nii.gz
"""
#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib


# ============================================================
# ROI NAME → JHU LABEL ID  (same mapping as create_glass_brains.py)
# ============================================================

ROI_NAME_TO_LABEL_ID = {
    "MCP":      1,
    "genu_CC":  3,
    "body_CC":  4,
    "splenium_CC": 5,
    "Fx":       6,
    "CST_r":    7,  "CST_l":    8,
    "ML_r":     9,  "ML_l":    10,
    "ICP_r":   11,  "ICP_l":   12,
    "SCP_r":   13,  "SCP_l":   14,
    "CP_r":    15,  "CP_l":    16,
    "ALIC_r":  17,  "ALIC_l":  18,
    "PLIC_r":  19,  "PLIC_l":  20,
    "RLIC_r":  21,  "RLIC_l":  22,
    "ACR_r":   23,  "ACR_l":   24,
    "SCR_r":   25,  "SCR_l":   26,
    "PCR_r":   27,  "PCR_l":   28,
    "PTR_r":   29,  "PTR_l":   30,
    "SS_r":    31,  "SS_l":    32,
    "EC_r":    33,  "EC_l":    34,
    "Cingulum_cingulate_gyrus_r": 35,
    "Cingulum_cingulate_gyrus_l": 36,
    "Cingulum_hippocampus_r":     37,
    "Cingulum_hippocampus_l":     38,
    # 39, 40 = tapetum in some atlases
    "SLF_r":   41,  "SLF_l":   42,
    "SFOF_r":  43,  "SFOF_l":  44,
    "UF_r":    45,  "UF_l":    46,
}

# Aliases: normalize common CSV variants to the canonical names above
ROI_ALIASES = {
    "Cing_cing_r":  "Cingulum_cingulate_gyrus_r",
    "Cing_cing_l":  "Cingulum_cingulate_gyrus_l",
    "Cing_hipp_r":  "Cingulum_hippocampus_r",
    "Cing_hipp_l":  "Cingulum_hippocampus_l",
    "cingulum_cingulate_gyrus_r": "Cingulum_cingulate_gyrus_r",
    "cingulum_cingulate_gyrus_l": "Cingulum_cingulate_gyrus_l",
    "cingulum_hippocampus_r":     "Cingulum_hippocampus_r",
    "cingulum_hippocampus_l":     "Cingulum_hippocampus_l",
}


def normalize_roi_name(name):
    """Normalize ROI name to match the label mapping."""
    name = str(name).strip()
    name = name.replace("  ", " ").replace(" ", "_")
    while "__" in name:
        name = name.replace("__", "_")
    # Check aliases
    if name in ROI_ALIASES:
        name = ROI_ALIASES[name]
    # Also check case-insensitive
    lower = name.lower()
    for alias_key, alias_val in ROI_ALIASES.items():
        if lower == alias_key.lower():
            return alias_val
    return name


# ============================================================
# Timepoint helpers
# ============================================================

TP_CODE = {
    "00-admission": "72h", "03-months": "3m", "12-months": "12m",
    "72h": "72h", "3m": "3m", "12m": "12m",
}

TP_REVERSE = {
    "72h": "00-admission", "3m": "03-months", "12m": "12-months",
}


def resolve_tp_folder(tp):
    return TP_REVERSE.get(tp, tp)


def resolve_base(template_root, tp):
    tp_folder = resolve_tp_folder(tp)
    return Path(template_root) / tp_folder / "template_space" / "fod_template"


# ============================================================
# Image helpers
# ============================================================

def load_img(path):
    img = nib.load(str(path))
    data = img.get_fdata().astype(np.float32)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return img, data


def save_img(ref_img, data, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = nib.Nifti1Image(data.astype(np.float32), ref_img.affine, ref_img.header)
    out.set_data_dtype(np.float32)
    nib.save(out, str(out_path))
    print(f"[saved] {out_path}")


def find_existing(candidates):
    for p in candidates:
        p = Path(p)
        if p.is_file():
            return p
    return None


def same_space(ref_img, img, ref_name, img_name):
    if ref_img.shape != img.shape:
        raise ValueError(f"Shape mismatch: {ref_name} {ref_img.shape} vs {img_name} {img.shape}")
    if not np.allclose(ref_img.affine, img.affine, atol=1e-4):
        print(f"[warning] affine mismatch: {ref_name} vs {img_name}.")


# ============================================================
# CSV loading
# ============================================================

def first_existing_csv(candidates, label):
    for p in candidates:
        p = Path(p)
        if p.is_file():
            print(f"[info] Using {label}: {p}")
            return p
    print(f"[warning] Could not find {label}. Tried:")
    for p in candidates:
        print(f"  - {p}")
    return None


def get_summary_csvs(base, suffix, thr_tag):
    jhu_space = base / "JHU_space"

    fa_csv = first_existing_csv([
        jhu_space / "JHU_voxels_FA_MD" / f"group_effect_summary_voxels_gt{thr_tag}{suffix}.csv",
        jhu_space / f"group_effect_summary_voxels_gt{thr_tag}{suffix}.csv",
    ], "FA/MD summary CSV")

    fwfa_csv = first_existing_csv([
        jhu_space / "JHU_voxels_FWE" / f"group_effect_summary_voxels_fwe_gt{thr_tag}{suffix}.csv",
        jhu_space / f"group_effect_summary_voxels_fwe_gt{thr_tag}{suffix}.csv",
    ], "FW-FA/FW-MD summary CSV")

    fd_csv = first_existing_csv([
        jhu_space / f"group_effect_summary_fixels_gt{thr_tag}_FD_FAreg{suffix}.csv",
    ], "FD fixel summary CSV")

    return fa_csv, fwfa_csv, fd_csv


def load_summary_values(csv_path, metric_name, thr, voxel_counts=None):
    """
    Load ROI-level summary values from CSV.

    Returns df with columns: roi, mean_d_gt, abs_mean_d_gt, focality_value, n_total, n_gt

    Focality computation (for overlay brain maps):
      voxel-normalised weighted focality = (mean_abs_d_gt - thr) × n_gt / n_vox

    where n_vox is the number of VOXELS in the ROI (from voxel_counts dict),
    regardless of whether the metric is voxel-based or fixel-based.
    This makes focality comparable across FA/FW-FA (voxel metrics) and
    FD (fixel metric) by asking: "per voxel of brain tissue, how much
    suprathreshold effect is there?"

    If voxel_counts is None, falls back to mean_abs_d_gt - thr (per-element excess).

    Parameters:
      voxel_counts: dict of {roi_name: n_total_voxels} from the FA CSV.
                    Used as the common denominator for all metrics.
    """
    if csv_path is None:
        raise FileNotFoundError(f"Missing CSV for metric {metric_name}")

    df = pd.read_csv(csv_path)

    if "metric" in df.columns:
        df["metric"] = df["metric"].astype(str)
        df = df[df["metric"] == metric_name].copy()

    if df.empty:
        raise ValueError(f"No rows for metric={metric_name} in {csv_path}")

    if "roi" not in df.columns:
        raise ValueError(f"{csv_path} does not contain 'roi' column")

    # Find the signed d column
    if "mean_d_gt" not in df.columns:
        for fallback in ["mean_signed_d", "mean_d", "d"]:
            if fallback in df.columns:
                df["mean_d_gt"] = df[fallback]
                break
    if "mean_d_gt" not in df.columns:
        raise ValueError(f"{csv_path} has no mean_d_gt or fallback d column")

    df["roi"] = df["roi"].astype(str).str.strip()
    df["mean_d_gt"] = pd.to_numeric(df["mean_d_gt"], errors="coerce")
    df["abs_mean_d_gt"] = df["mean_d_gt"].abs()

    # Find n_total and n_gt columns
    n_total_col = None
    n_gt_col = None
    for c in df.columns:
        lc = c.lower()
        if lc.startswith("n_total"):
            n_total_col = c
        if lc.startswith("n_") and "|d|>" in lc:
            n_gt_col = c

    df["n_total"] = pd.to_numeric(df[n_total_col], errors="coerce") if n_total_col else np.nan
    df["n_gt"] = pd.to_numeric(df[n_gt_col], errors="coerce") if n_gt_col else np.nan

    # Focality value for overlay maps
    if "mean_abs_d_gt" in df.columns:
        mean_abs = pd.to_numeric(df["mean_abs_d_gt"], errors="coerce")
        excess = np.maximum(mean_abs - thr, 0)

        if voxel_counts is not None and n_gt_col is not None:
            # Voxel-normalised: (mean_abs - thr) × n_gt / n_voxels_in_ROI
            n_vox = df["roi"].map(voxel_counts)
            n_gt = df["n_gt"]
            df["focality_value"] = excess * n_gt / n_vox
            # Handle missing voxel counts (fall back to per-element excess)
            missing_vox = n_vox.isna()
            if missing_vox.any():
                df.loc[missing_vox, "focality_value"] = excess[missing_vox]
                print(f"    [{metric_name}] WARNING: {missing_vox.sum()} ROIs missing voxel counts, using per-element excess")
            print(f"    [{metric_name}] focality = (mean_abs_d_gt - {thr}) × n_gt / n_vox "
                  f"(range: {df['focality_value'].min():.6f} to {df['focality_value'].max():.6f})")
        else:
            # Fallback: per-element excess (no normalisation)
            df["focality_value"] = excess
            print(f"    [{metric_name}] focality = mean_abs_d_gt - {thr} "
                  f"(range: {df['focality_value'].min():.6f} to {df['focality_value'].max():.6f})")
    else:
        df["focality_value"] = np.maximum(np.abs(df["mean_d_gt"]) - thr, 0)
        print(f"    [{metric_name}] focality = |mean_d_gt| - {thr} (last fallback)")

    out = df[["roi", "mean_d_gt", "abs_mean_d_gt", "focality_value"]].copy()
    out = out.dropna(subset=["roi"])
    return out


def extract_voxel_counts(csv_path):
    """
    Extract {roi: n_total_voxels} from the FA voxel-based CSV.
    Used as common denominator for voxel-normalised focality across all metrics.
    """
    df = pd.read_csv(csv_path)

    if "metric" in df.columns:
        df = df[df["metric"] == "FA"].copy()

    roi_col = "roi" if "roi" in df.columns else None
    if roi_col is None:
        raise ValueError(f"No 'roi' column in {csv_path}")

    n_total_col = None
    for c in df.columns:
        if c.lower().startswith("n_total"):
            n_total_col = c
            break

    if n_total_col is None:
        raise ValueError(f"No n_total column in {csv_path}")

    df[roi_col] = df[roi_col].astype(str).str.strip()
    df[n_total_col] = pd.to_numeric(df[n_total_col], errors="coerce")

    counts = dict(zip(df[roi_col], df[n_total_col]))
    print(f"  [voxel_counts] Extracted {len(counts)} ROIs from {csv_path}")
    print(f"  [voxel_counts] Range: {min(counts.values()):.0f} to {max(counts.values()):.0f} voxels")
    return counts


# ============================================================
# Label-based ROI painting  (RELIABLE — matches old pipeline)
# ============================================================

def label_paint_map(label_img, labels_data, values_df, value_col):
    """
    Paint ROI values into a volume using JHU label indices.

    This is the SAME approach as the original create_glass_brains.py:
      out[labels == label_id] = value

    No missing masks, no overlap averaging — each voxel belongs
    to exactly one label.
    """
    shape = labels_data.shape
    out = np.zeros(shape, dtype=np.float32)

    n_painted = 0
    n_skipped = 0
    skipped_rois = []

    for row in values_df.itertuples(index=False):
        roi_raw = str(row.roi)
        roi = normalize_roi_name(roi_raw)
        value = getattr(row, value_col)

        if pd.isna(value):
            continue

        if roi not in ROI_NAME_TO_LABEL_ID:
            n_skipped += 1
            skipped_rois.append(roi_raw)
            continue

        label_id = ROI_NAME_TO_LABEL_ID[roi]
        mask = labels_data == label_id
        n_voxels = int(mask.sum())

        if n_voxels == 0:
            n_skipped += 1
            skipped_rois.append(f"{roi_raw} (label={label_id}, 0 voxels)")
            continue

        out[mask] = float(value)
        n_painted += 1

    print(f"[label-paint] Painted {n_painted} ROIs for '{value_col}'")
    if n_skipped > 0:
        print(f"[label-paint] Skipped {n_skipped} ROIs: {skipped_rois[:15]}")
    print(f"[label-paint] Volume range: [{out.min():.6f}, {out.max():.6f}]")

    return out


# ============================================================
# Mask-based ROI painting  (fallback if no --jhu-labels)
# ============================================================

def get_roi_mask(jhu_space, roi):
    return find_existing([
        jhu_space / "FA_ROIs" / "nii" / f"{roi}_FAtemplate_bin.nii.gz",
    ])


def mask_paint_map(jhu_space, ref_img, values_df, value_col, combine_mode="mean"):
    """
    Fill each ROI binary mask with one ROI-level value.
    WARNING: ROIs without matching mask files will be silently skipped.
    """
    shape = ref_img.shape
    acc = np.zeros(shape, dtype=np.float32)
    count = np.zeros(shape, dtype=np.float32)
    best = np.zeros(shape, dtype=np.float32)
    best_abs = np.zeros(shape, dtype=np.float32)

    n_used = 0
    missing_masks = []

    for row in values_df.itertuples(index=False):
        roi = str(row.roi)
        value = getattr(row, value_col)
        if pd.isna(value):
            continue

        mask_path = get_roi_mask(jhu_space, roi)
        if mask_path is None:
            missing_masks.append(roi)
            continue

        mask_img, mask_data = load_img(mask_path)
        same_space(ref_img, mask_img, "reference", str(mask_path))
        mask = mask_data > 0

        if combine_mode == "mean":
            acc[mask] += float(value)
            count[mask] += 1
        elif combine_mode == "absmax":
            vabs = abs(float(value))
            take = mask & (vabs > best_abs)
            best[take] = float(value)
            best_abs[take] = vabs

        n_used += 1

    if combine_mode == "mean":
        out = np.zeros(shape, dtype=np.float32)
        valid = count > 0
        out[valid] = acc[valid] / count[valid]
    else:
        out = best

    print(f"[mask-paint] used {n_used} ROI values for {value_col}")
    if missing_masks:
        print(f"[mask-paint] ⚠ MISSING MASKS for {len(missing_masks)} ROIs: {missing_masks[:15]}")
    return out


# ============================================================
# Spatial method helpers (unchanged from previous version)
# ============================================================

def get_fd_spatial_map(jhu_space, roi, suffix, allow_fallback=False):
    candidates = [
        jhu_space / "JHU_fixels_raw_FAreg" / roi / f"results_lm_fd_sm_sifted{suffix}" / f"d_vox_mean{suffix}.nii.gz",
    ]
    if allow_fallback:
        candidates.extend([
            jhu_space / "JHU_fixels_raw_FAreg" / roi / f"results_lm_fd_sm_sifted{suffix}" / "d_vox_mean.nii.gz",
            jhu_space / "JHU_fixels_raw_FAreg" / roi / "results_lm_fd_sm_sifted" / "d_vox_mean.nii.gz",
        ])
    return find_existing(candidates)


def get_fa_spatial_map(jhu_space, roi, suffix, allow_fallback=False):
    candidates = [
        jhu_space / "JHU_voxels_FA_MD" / f"voxel_data_roi{suffix}" / roi / f"FA_stats_{roi}{suffix}" / f"results_lm_group{suffix}.d.nii.gz",
        jhu_space / f"voxel_data_roi{suffix}" / roi / f"FA_stats_{roi}{suffix}" / f"results_lm_group{suffix}.d.nii.gz",
    ]
    if allow_fallback:
        candidates.extend([
            jhu_space / "JHU_voxels_FA_MD" / f"voxel_data_roi{suffix}" / roi / f"FA_stats_{roi}{suffix}" / "results_lm_group.d.nii.gz",
            jhu_space / f"voxel_data_roi{suffix}" / roi / f"FA_stats_{roi}{suffix}" / "results_lm_group.d.nii.gz",
        ])
    return find_existing(candidates)


def get_fwfa_spatial_map(jhu_space, roi, suffix, allow_fallback=False):
    candidates = [
        jhu_space / "JHU_voxels_FWE" / f"voxel_data_roi_fwe{suffix}" / roi / f"FA_fwe_stats_{roi}{suffix}" / f"results_lm_group{suffix}.d.nii.gz",
        jhu_space / f"voxel_data_roi_fwe{suffix}" / roi / f"FA_fwe_stats_{roi}{suffix}" / f"results_lm_group{suffix}.d.nii.gz",
    ]
    if allow_fallback:
        candidates.extend([
            jhu_space / "JHU_voxels_FWE" / f"voxel_data_roi_fwe{suffix}" / roi / f"FA_fwe_stats_{roi}{suffix}" / "results_lm_group.d.nii.gz",
            jhu_space / f"voxel_data_roi_fwe{suffix}" / roi / f"FA_fwe_stats_{roi}{suffix}" / "results_lm_group.d.nii.gz",
        ])
    return find_existing(candidates)


def combine_spatial_roi_maps(paths, combine_mode="mean"):
    if not paths:
        raise ValueError("No paths provided for spatial combination.")
    ref_img, first = load_img(paths[0])
    shape = first.shape

    if combine_mode == "mean":
        acc = np.zeros(shape, dtype=np.float32)
        count = np.zeros(shape, dtype=np.float32)
        for p in paths:
            img, data = load_img(p)
            same_space(ref_img, img, "reference", str(p))
            mask = np.isfinite(data) & (data != 0)
            acc[mask] += data[mask]
            count[mask] += 1
        out = np.zeros(shape, dtype=np.float32)
        valid = count > 0
        out[valid] = acc[valid] / count[valid]
        return ref_img, out

    if combine_mode == "absmax":
        out = np.zeros(shape, dtype=np.float32)
        best_abs = np.zeros(shape, dtype=np.float32)
        for p in paths:
            img, data = load_img(p)
            same_space(ref_img, img, "reference", str(p))
            abs_data = np.abs(data)
            take = abs_data > best_abs
            out[take] = data[take]
            best_abs[take] = abs_data[take]
        return ref_img, out

    raise ValueError(f"Unknown combine_mode: {combine_mode}")


def discover_rois(jhu_space):
    roi_names = set()
    for root_candidate in [
        jhu_space / "JHU_fixels_raw_FAreg",
        jhu_space / "JHU_voxels_FA_MD" / "voxel_data_roi_MRupdate",
        jhu_space / "voxel_data_roi_MRupdate",
        jhu_space / "JHU_voxels_FWE" / "voxel_data_roi_fwe_MRupdate",
        jhu_space / "voxel_data_roi_fwe_MRupdate",
    ]:
        if root_candidate.is_dir():
            for p in root_candidate.iterdir():
                if p.is_dir():
                    roi_names.add(p.name)
    mask_root = jhu_space / "FA_ROIs" / "nii"
    if mask_root.is_dir():
        for p in mask_root.glob("*_FAtemplate_bin.nii.gz"):
            roi_names.add(p.name.replace("_FAtemplate_bin.nii.gz", ""))
    return sorted(roi_names)


def focality_from_d(d_map, thr):
    return np.maximum(np.abs(d_map) - thr, 0).astype(np.float32)


def print_found(label, paths):
    print(f"\n[{label}] found {len(paths)} ROI spatial maps")
    for p in paths[:8]:
        print(f"  - {p}")
    if len(paths) > 8:
        print(f"  ... plus {len(paths) - 8} more")


# ============================================================
# Save maps
# ============================================================

def save_metric_and_derived_maps(
    ref_img, FA, FW, FD, outdir, tp_code, focality_mode,
    thr=0.20,
    FA_foc=None, FW_foc=None, FD_foc=None,
):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Signed d maps
    save_img(ref_img, FA, outdir / f"dmap_FA_{tp_code}.nii.gz")
    save_img(ref_img, FW, outdir / f"dmap_FW-FA_{tp_code}.nii.gz")
    save_img(ref_img, FD, outdir / f"dmap_FD_{tp_code}.nii.gz")

    # Focality maps (mean_abs_d_gt - thr, or spatial per-voxel excess)
    if focality_mode == "spatial":
        FA_foc = focality_from_d(FA, thr)
        FW_foc = focality_from_d(FW, thr)
        FD_foc = focality_from_d(FD, thr)

    if FA_foc is None or FW_foc is None or FD_foc is None:
        raise ValueError("Focality maps were not provided.")

    save_img(ref_img, FA_foc, outdir / f"focality_FA_{tp_code}.nii.gz")
    save_img(ref_img, FW_foc, outdir / f"focality_FW-FA_{tp_code}.nii.gz")
    save_img(ref_img, FD_foc, outdir / f"focality_FD_{tp_code}.nii.gz")

    # Dissociation = |d_A| - |d_B|  (Methods 2.6.3)
    # FA, FW, FD here are painted with mean_d_gt (signed).
    # Dissociation compares effect MAGNITUDES, so we take |d|.
    abs_FA = np.abs(FA)
    abs_FW = np.abs(FW)
    abs_FD = np.abs(FD)

    save_img(ref_img, abs_FW - abs_FA, outdir / f"dissoc_FW-FA-minus-FA_{tp_code}.nii.gz")
    save_img(ref_img, abs_FD - abs_FA, outdir / f"dissoc_FD-minus-FA_{tp_code}.nii.gz")
    save_img(ref_img, abs_FD - abs_FW, outdir / f"dissoc_FD-minus-FW-FA_{tp_code}.nii.gz")

    print(f"  Focality ranges: FA [{FA_foc.min():.4f}, {FA_foc.max():.4f}], "
          f"FW-FA [{FW_foc.min():.4f}, {FW_foc.max():.4f}], "
          f"FD [{FD_foc.min():.4f}, {FD_foc.max():.4f}]")
    print(f"  Dissociation ranges (|d_A| - |d_B|):")
    print(f"    FW-FA - FA:  [{(abs_FW - abs_FA).min():.4f}, {(abs_FW - abs_FA).max():.4f}]")
    print(f"    FD - FA:     [{(abs_FD - abs_FA).min():.4f}, {(abs_FD - abs_FA).max():.4f}]")
    print(f"    FD - FW-FA:  [{(abs_FD - abs_FW).min():.4f}, {(abs_FD - abs_FW).max():.4f}]")


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser(
        description="Create overlay-ready dissociation and focality NIfTI maps."
    )
    ap.add_argument("--template-root",
        default="/path/to/mTBI_Trondheim")
    ap.add_argument("--tp", required=True,
        choices=["00-admission", "03-months", "12-months", "72h", "3m", "12m"])
    ap.add_argument("--out-suffix", default="_MRupdate")
    ap.add_argument("--thr", type=float, default=0.20)
    ap.add_argument("--method", choices=["both", "spatial", "roi_fill"], default="both")
    ap.add_argument("--combine-mode", choices=["mean", "absmax"], default="mean")
    ap.add_argument("--roi-fill-combine-mode", choices=["mean", "absmax"], default="mean")
    ap.add_argument("--allow-unsuffixed-fallback", action="store_true")
    ap.add_argument("--outdir-spatial", default=None)
    ap.add_argument("--outdir-roifill", default=None)

    # NEW: label-based painting
    ap.add_argument("--jhu-labels", default=None,
        help="Path to JHU labels NIfTI (e.g. JHU_labels_in_FAtemplate.nii.gz). "
             "When provided, ROI-fill uses label indices instead of per-ROI masks. "
             "This matches the original create_glass_brains.py approach and avoids "
             "missing-mask problems.")

    args = ap.parse_args()

    tp_folder = resolve_tp_folder(args.tp)
    tp_code = TP_CODE.get(args.tp, TP_CODE.get(tp_folder, args.tp))

    base = resolve_base(args.template_root, args.tp)
    jhu_space = base / "JHU_space"
    thr_tag = f"{args.thr:.2f}".replace(".", "p")

    outdir_spatial = (
        Path(args.outdir_spatial) if args.outdir_spatial
        else jhu_space / f"group_effect_overlay_maps{args.out_suffix}_spatial_{args.combine_mode}"
    )
    outdir_roifill = (
        Path(args.outdir_roifill) if args.outdir_roifill
        else jhu_space / f"group_effect_overlay_maps{args.out_suffix}_roi_fill"
    )

    # Load JHU labels if provided
    label_img = None
    labels_data = None
    if args.jhu_labels:
        label_path = Path(args.jhu_labels)
        if not label_path.is_file():
            raise SystemExit(f"JHU labels file not found: {label_path}")
        label_img, labels_data = load_img(label_path)
        labels_data = np.round(labels_data).astype(np.int32)
        unique_labels = np.unique(labels_data)
        print(f"[info] Loaded JHU labels: {label_path}")
        print(f"[info] Label volume shape: {labels_data.shape}")
        print(f"[info] Unique labels: {len(unique_labels)} (range {unique_labels.min()}-{unique_labels.max()})")

    print("=== PATH DEBUG ===")
    print(f"template_root    : {args.template_root}")
    print(f"tp               : {args.tp} -> {tp_folder} -> {tp_code}")
    print(f"base             : {base}")
    print(f"jhu_space        : {jhu_space}")
    print(f"out_suffix       : {args.out_suffix}")
    print(f"threshold        : {args.thr}")
    print(f"method           : {args.method}")
    print(f"jhu_labels       : {args.jhu_labels or '(not set — using per-ROI masks)'}")
    print(f"outdir_spatial   : {outdir_spatial}")
    print(f"outdir_roifill   : {outdir_roifill}")
    print("==================")

    if not jhu_space.is_dir():
        raise SystemExit(f"JHU_space not found: {jhu_space}")

    rois = discover_rois(jhu_space)
    print(f"Discovered {len(rois)} ROI names")
    if not rois:
        raise SystemExit("No ROI folders/masks discovered.")

    # Get a reference image for the spatial method or mask-based fallback
    ref_img = None
    if args.jhu_labels:
        ref_img = label_img
    else:
        for roi in rois:
            for getter in [get_fa_spatial_map, get_fwfa_spatial_map, get_fd_spatial_map]:
                p = getter(jhu_space, roi, args.out_suffix, allow_fallback=args.allow_unsuffixed_fallback)
                if p is not None:
                    ref_img, _ = load_img(p)
                    break
            if ref_img is not None:
                break
        if ref_img is None:
            mask_path = get_roi_mask(jhu_space, rois[0]) if rois else None
            if mask_path:
                ref_img, _ = load_img(mask_path)
            else:
                raise RuntimeError("Could not find any reference image.")

    # --------------------------------------------------------
    # SPATIAL METHOD
    # --------------------------------------------------------
    if args.method in ["both", "spatial"]:
        print("\n=== Creating SPATIAL maps ===")

        fa_paths, fwfa_paths, fd_paths = [], [], []
        missing = {"FA": [], "FW-FA": [], "FD": []}

        for roi in rois:
            fa = get_fa_spatial_map(jhu_space, roi, args.out_suffix, args.allow_unsuffixed_fallback)
            fwfa = get_fwfa_spatial_map(jhu_space, roi, args.out_suffix, args.allow_unsuffixed_fallback)
            fd = get_fd_spatial_map(jhu_space, roi, args.out_suffix, args.allow_unsuffixed_fallback)

            if fa: fa_paths.append(fa)
            else: missing["FA"].append(roi)
            if fwfa: fwfa_paths.append(fwfa)
            else: missing["FW-FA"].append(roi)
            if fd: fd_paths.append(fd)
            else: missing["FD"].append(roi)

        print_found("FA", fa_paths)
        print_found("FW-FA", fwfa_paths)
        print_found("FD", fd_paths)
        for m, v in missing.items():
            print(f"  {m}: {len(v)} missing")

        if not fa_paths: raise SystemExit("No FA spatial maps.")
        if not fwfa_paths: raise SystemExit("No FW-FA spatial maps.")
        if not fd_paths: raise SystemExit("No FD spatial maps.")

        FA_img, FA = combine_spatial_roi_maps(fa_paths, args.combine_mode)
        FW_img, FW = combine_spatial_roi_maps(fwfa_paths, args.combine_mode)
        FD_img, FD = combine_spatial_roi_maps(fd_paths, args.combine_mode)

        save_metric_and_derived_maps(
            ref_img=FD_img, FA=FA, FW=FW, FD=FD,
            outdir=outdir_spatial, tp_code=tp_code,
            focality_mode="spatial", thr=args.thr,
        )

    # --------------------------------------------------------
    # ROI-FILL METHOD
    # --------------------------------------------------------
    if args.method in ["both", "roi_fill"]:
        print("\n=== Creating ROI-FILL maps ===")

        fa_csv, fwfa_csv, fd_csv = get_summary_csvs(base, args.out_suffix, thr_tag)
        if fa_csv is None: raise SystemExit("Could not find FA summary CSV.")
        if fwfa_csv is None: raise SystemExit("Could not find FW-FA summary CSV.")
        if fd_csv is None: raise SystemExit("Could not find FD summary CSV.")

        # Extract voxel counts from FA CSV — used as common denominator
        # for voxel-normalised focality across all metrics
        voxel_counts = extract_voxel_counts(fa_csv)

        fa_vals = load_summary_values(fa_csv, "FA", args.thr, voxel_counts=voxel_counts)
        fwfa_vals = load_summary_values(fwfa_csv, "FA_fwe", args.thr, voxel_counts=voxel_counts)
        fd_vals = load_summary_values(fd_csv, "FD", args.thr, voxel_counts=voxel_counts)

        # Debug: print value ranges
        for name, vals in [("FA", fa_vals), ("FW-FA", fwfa_vals), ("FD", fd_vals)]:
            foc = vals["focality_value"]
            d = vals["mean_d_gt"]
            print(f"  {name:>6}: {len(vals)} ROIs, "
                  f"focality range [{foc.min():.6f}, {foc.max():.6f}], "
                  f"mean_d range [{d.min():.4f}, {d.max():.4f}]")

        if args.jhu_labels and label_img is not None:
            # ---- LABEL-BASED PAINTING (matches old pipeline) ----
            print("\n  Using LABEL-BASED painting (--jhu-labels)")

            FA = label_paint_map(label_img, labels_data, fa_vals, "mean_d_gt")
            FW = label_paint_map(label_img, labels_data, fwfa_vals, "mean_d_gt")
            FD = label_paint_map(label_img, labels_data, fd_vals, "mean_d_gt")

            FA_foc = label_paint_map(label_img, labels_data, fa_vals, "focality_value")
            FW_foc = label_paint_map(label_img, labels_data, fwfa_vals, "focality_value")
            FD_foc = label_paint_map(label_img, labels_data, fd_vals, "focality_value")

            save_metric_and_derived_maps(
                ref_img=label_img, FA=FA, FW=FW, FD=FD,
                outdir=outdir_roifill, tp_code=tp_code,
                focality_mode="roi_fill", thr=args.thr,
                FA_foc=FA_foc, FW_foc=FW_foc, FD_foc=FD_foc,
            )
        else:
            # ---- MASK-BASED PAINTING (fallback) ----
            print("\n  Using MASK-BASED painting (no --jhu-labels)")

            FA = mask_paint_map(jhu_space, ref_img, fa_vals, "mean_d_gt", args.roi_fill_combine_mode)
            FW = mask_paint_map(jhu_space, ref_img, fwfa_vals, "mean_d_gt", args.roi_fill_combine_mode)
            FD = mask_paint_map(jhu_space, ref_img, fd_vals, "mean_d_gt", args.roi_fill_combine_mode)

            FA_foc = mask_paint_map(jhu_space, ref_img, fa_vals, "focality_value", "mean")
            FW_foc = mask_paint_map(jhu_space, ref_img, fwfa_vals, "focality_value", "mean")
            FD_foc = mask_paint_map(jhu_space, ref_img, fd_vals, "focality_value", "mean")

            save_metric_and_derived_maps(
                ref_img=ref_img, FA=FA, FW=FW, FD=FD,
                outdir=outdir_roifill, tp_code=tp_code,
                focality_mode="roi_fill", thr=args.thr,
                FA_foc=FA_foc, FW_foc=FW_foc, FD_foc=FD_foc,
            )

    print("\n✅ Done.")
    if args.method in ["both", "spatial"]:
        print(f"  Spatial maps: {outdir_spatial}")
    if args.method in ["both", "roi_fill"]:
        print(f"  ROI-fill maps: {outdir_roifill}")


if __name__ == "__main__":
    main()
