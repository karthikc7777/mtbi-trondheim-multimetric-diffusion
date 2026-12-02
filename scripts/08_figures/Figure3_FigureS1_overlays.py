#!/usr/bin/env python3
"""
Plot dissociation and focality NIfTI volumes as anatomical overlays on MNI152 T1.

Updated for current mTBI_Trondheim / MR-update workflow.

This version can read overlay maps from separate timepoint folders:

  00-admission/.../JHU_space/group_effect_overlay_maps_MRupdate
  03-months/.../JHU_space/group_effect_overlay_maps_MRupdate
  12-months/.../JHU_space/group_effect_overlay_maps_MRupdate

Expected filenames in each folder:

Focality:
  focality_FA_72h.nii.gz
  focality_FW-FA_72h.nii.gz
  focality_FD_72h.nii.gz
  (etc. for 3m, 12m)

Dissociation:
  dissoc_FW-FA-minus-FA_72h.nii.gz
  dissoc_FD-minus-FA_72h.nii.gz
  dissoc_FD-minus-FW-FA_72h.nii.gz
  (etc. for 3m, 12m)

Panel labels:
  Figure 7 dissociation:
    (A) FW-FA minus FA
    (B) FD minus FA
    (C) FD minus FW-FA

  Figure 8 focality:
    (A) FA
    (B) FW-FA
    (C) FD

Focality colourbar modes (--focality-colorbar-mode):
  per-metric      Per-metric colourbars with independent scales (default).
  voxel-grouped   One shared colourbar across FA + FW-FA (voxel scale) plus a
                  separate colourbar for FD (fixel scale). Recommended when
                  FA and FW-FA share the same vmax.
  shared          One colourbar across all three metrics (only sensible if
                  FA, FW-FA, and FD are on the same numerical scale).

  --shared-focality-colorbar is kept for backwards compatibility and is
  equivalent to --focality-colorbar-mode shared.

Colour-scale audit (added):
  For every map the script prints, and writes to <figure>_colour_scale_audit.csv,
  the maximum |value|, the 95th/99th percentiles of non-zero values, and the
  percentage of non-zero voxels above the colour-scale limit. When any plotted
  value exceeds the limit, the colourbar gets an arrowhead (extend="max" for
  focality, extend="both" for dissociation) so clipping is visible.

  Any --focality-vmax-* or --dissoc-vmax argument accepts "auto": the limit is
  then the --auto-percentile (default 99) of non-zero |values| pooled across
  the maps that share that colourbar, rounded up to two significant figures.

Example:

  # Voxel-grouped (recommended): one bar for FA+FW-FA, one for FD.
  python plot_mni_overlays_v2_Figure3_journal.py \
    --auto-paths \
    --overlay-subdir group_effect_overlay_maps_MRupdate_roi_fill \
    --out-dir ../figures \
    --focality-threshold 0 \
    --focality-vmax-fa 0.20 \
    --focality-vmax-fwfa 0.20 \
    --focality-vmax-fd 0.02 \
    --focality-colorbar-mode voxel-grouped

  # Per-metric colourbars (independent scales for all three rows):
  python plot_mni_overlays.py \
    --auto-paths \
    --overlay-subdir group_effect_overlay_maps_MRupdate_roi_fill \
    --out-dir ../figures \
    --focality-threshold 0 \
    --focality-vmax-fa 0.20 \
    --focality-vmax-fwfa 0.20 \
    --focality-vmax-fd 0.02

  # Single shared colourbar across all metrics (autoscale from data):
  python plot_mni_overlays.py \
    --auto-paths \
    --overlay-subdir group_effect_overlay_maps_MRupdate_spatial_mean \
    --out-dir .../figures \
    --focality-threshold 0 \
    --focality-colorbar-mode shared
"""

import os
import csv
import math
import argparse
import numpy as np
import nibabel as nib
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib import gridspec
from nilearn import plotting, datasets


# ============================================================
# CONFIGURATION
# ============================================================

TIMEPOINTS = ["72h", "3m", "12m"]

TP_TITLES = {
    "72h": "72 hours",
    "3m": "3 months",
    "12m": "12 months",
}

TP_TO_FOLDER = {
    "72h": "00-admission",
    "3m": "03-months",
    "12m": "12-months",
}

TP_ALIASES = {
    "72h": [
        "72h",
        "72-hours",
        "72hours",
        "00-admission",
        "00admission",
        "admission",
    ],
    "3m": [
        "3m",
        "03m",
        "3-months",
        "03-months",
        "3months",
        "03months",
    ],
    "12m": [
        "12m",
        "12-months",
        "12months",
    ],
}

FOCALITY_METRICS = ["FA", "FW-FA", "FD"]

FOCALITY_PANEL_LABELS = {
    "FA": "(A)",
    "FW-FA": "(B)",
    "FD": "(C)",
}

# Per-metric colourbar labels for the focality figure.
# FD is flagged as fixel-scale so readers see at a glance that its values are
# computed on a different denominator than FA/FW-FA (multiple fixels per voxel
# in crossing-fibre regions). Cross-metric magnitude comparisons should be
# interpreted with reference to the per-metric scales — see paper Methods.
FOCALITY_CBAR_LABELS = {
    "FA":    "FA\nfocality\nindex",
    "FW-FA": "FW-FA\nfocality\nindex",
    "FD":    "FD\nfocality\nindex\n(fixel scale)",
}

FOCALITY_PATTERN = "focality_{metric}_{tp}.nii.gz"

DISSOC_COMPARISONS = [
    {"label": "FW-FA \u2212 FA", "code": "FW-FA-minus-FA", "panel": "(A)"},
    {"label": "FD \u2212 FA", "code": "FD-minus-FA", "panel": "(B)"},
    {"label": "FD \u2212 FW-FA", "code": "FD-minus-FW-FA", "panel": "(C)"},
]

DISSOC_PATTERN = "dissoc_{code}_{tp}.nii.gz"


# ============================================================
# PATH HELPERS
# ============================================================

def infer_tp_dirs(template_root, overlay_subdir):
    tp_dirs = {}

    for tp_code, tp_folder in TP_TO_FOLDER.items():
        tp_dirs[tp_code] = os.path.join(
            template_root,
            tp_folder,
            "template_space",
            "fod_template",
            "JHU_space",
            overlay_subdir,
        )

    return tp_dirs


def build_timepoint_aliases(tp):
    aliases = TP_ALIASES.get(tp, [tp])
    seen = set()
    out = []

    for x in aliases:
        if x not in seen:
            out.append(x)
            seen.add(x)

    return out


def metric_aliases(metric):
    aliases = [
        metric,
        metric.replace("FW-FA", "FWFA"),
        metric.replace("FW-FA", "FW_FA"),
        metric.replace("-", "_"),
        metric.replace("-", ""),
    ]

    seen = set()
    out = []

    for x in aliases:
        if x not in seen:
            out.append(x)
            seen.add(x)

    return out


def code_aliases(code):
    aliases = [
        code,
        code.replace("FW-FA", "FWFA"),
        code.replace("FW-FA", "FW_FA"),
        code.replace("-", "_"),
        code.replace("-", ""),
        code.replace("-minus-", "_minus_"),
        code.replace("-minus-", "-"),
    ]

    seen = set()
    out = []

    for x in aliases:
        if x not in seen:
            out.append(x)
            seen.add(x)

    return out


def find_volume(vol_dir, pattern, **kwargs):
    search_names = []

    if "tp" in kwargs:
        tp_aliases = build_timepoint_aliases(kwargs["tp"])
    else:
        tp_aliases = [kwargs.get("tp", "")]

    if "metric" in kwargs:
        for metric in metric_aliases(kwargs["metric"]):
            for tp in tp_aliases:
                local_kwargs = dict(kwargs)
                local_kwargs["metric"] = metric
                local_kwargs["tp"] = tp
                search_names.append(pattern.format(**local_kwargs))

    elif "code" in kwargs:
        for code in code_aliases(kwargs["code"]):
            for tp in tp_aliases:
                local_kwargs = dict(kwargs)
                local_kwargs["code"] = code
                local_kwargs["tp"] = tp
                search_names.append(pattern.format(**local_kwargs))

    else:
        for tp in tp_aliases:
            local_kwargs = dict(kwargs)
            local_kwargs["tp"] = tp
            search_names.append(pattern.format(**local_kwargs))

    expanded = []

    for fname in search_names:
        expanded.extend(
            [
                fname,
                fname.replace("FW-FA", "FWFA"),
                fname.replace("FW-FA", "FW_FA"),
                fname.replace("12m", "12-months"),
                fname.replace("3m", "03m"),
                fname.replace("72h", "72-hours"),
            ]
        )

    seen = set()
    expanded_unique = []

    for f in expanded:
        if f not in seen:
            expanded_unique.append(f)
            seen.add(f)

    for fname in expanded_unique:
        path = os.path.join(vol_dir, fname)
        if os.path.isfile(path):
            return path

    return None


def find_volume_for_tp(tp_dirs, tp, pattern, **kwargs):
    vol_dir = tp_dirs.get(tp)

    if not vol_dir:
        return None

    return find_volume(vol_dir, pattern, tp=tp, **kwargs)


# ============================================================
# PLOTTING HELPERS
# ============================================================

def save_figure(fig, out_path, png_dpi=300, tiff_dpi=600, pdf_dpi=600, save_pdf=True, save_svg=True):
    fig.savefig(out_path, dpi=png_dpi, bbox_inches="tight", facecolor="white")
    print(f"    \u2713 Saved: {out_path}")

    tiff_path = out_path.rsplit(".", 1)[0] + ".tiff"

    try:
        fig.savefig(
            tiff_path,
            dpi=tiff_dpi,
            bbox_inches="tight",
            facecolor="white",
            format="tiff",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        print(f"    \u2713 Saved: {tiff_path}")
    except Exception as e:
        print(f"    \u26a0 TIFF compression failed: {e}")
        fig.savefig(
            tiff_path,
            dpi=tiff_dpi,
            bbox_inches="tight",
            facecolor="white",
            format="tiff",
        )
        print(f"    \u2713 Saved TIFF without compression: {tiff_path}")

    if save_pdf:
        # Text, colourbars and labels are vector; the brain slices from nilearn
        # are embedded as raster images, rendered at pdf_dpi.
        pdf_path = out_path.rsplit(".", 1)[0] + ".pdf"
        fig.savefig(
            pdf_path,
            dpi=pdf_dpi,
            bbox_inches="tight",
            facecolor="white",
            format="pdf",
        )
        print(f"    \u2713 Saved: {pdf_path}")

    if save_svg:
        # Direct SVG export for Word. Converting the PDF to SVG instead
        # (pdftocairo) leaves a transparent sliver along the page edges.
        svg_path = out_path.rsplit(".", 1)[0] + ".svg"
        fig.savefig(
            svg_path,
            dpi=pdf_dpi,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor="white",
            format="svg",
        )
        print(f"    \u2713 Saved: {svg_path}")


def add_shared_colorbar(fig, cmap, vmin, vmax, label, cbar_left=0.905, extend="neither"):
    """
    One shared colourbar for the whole figure.
    """
    cbar_ax = fig.add_axes([cbar_left, 0.18, 0.025, 0.64])
    cbar_ax.set_facecolor("white")

    sm = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=plt.Normalize(vmin=vmin, vmax=vmax),
    )
    sm.set_array([])

    cbar = fig.colorbar(sm, cax=cbar_ax, extend=extend)

    cbar.set_label(
        label,
        fontsize=16,
        fontweight="bold",
        color="black",
        labelpad=18,
    )

    cbar.ax.tick_params(labelsize=14, colors="black", width=1.0, length=4)
    cbar.outline.set_edgecolor("black")
    cbar.outline.set_linewidth(0.8)

    for tl in cbar.ax.get_yticklabels():
        tl.set_color("black")

    return cbar


def add_row_colorbar(fig, cmap, vmin, vmax, label, ax_top, ax_bot, cbar_left=0.905, inset_frac=0.06, extend="neither"):
    """
    Add a colourbar aligned to one metric row.

    inset_frac shrinks the colourbar vertically within its row so that tick
    labels at the top of one colourbar do not collide with tick labels at the
    bottom of the next. Default 0.06 = 6% padding top and bottom, leaving the
    colourbar at ~88% of the full row height.
    """
    pos_top = ax_top.get_position()
    pos_bot = ax_bot.get_position()

    y0_full = pos_bot.y0
    y1_full = pos_top.y1
    full_height = y1_full - y0_full

    pad = full_height * inset_frac
    y0 = y0_full + pad
    y1 = y1_full - pad
    height = y1 - y0

    cbar_ax = fig.add_axes([cbar_left, y0, 0.022, height])
    cbar_ax.set_facecolor("white")

    sm = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=plt.Normalize(vmin=vmin, vmax=vmax),
    )
    sm.set_array([])

    cbar = fig.colorbar(sm, cax=cbar_ax, extend=extend)

    cbar.set_label(
        label,
        fontsize=16,
        fontweight="bold",
        color="black",
        labelpad=8,
    )

    cbar.ax.tick_params(labelsize=14, colors="black", width=0.8, length=3)
    cbar.outline.set_edgecolor("black")
    cbar.outline.set_linewidth(0.8)

    for tl in cbar.ax.get_yticklabels():
        tl.set_color("black")

    return cbar


def add_panel_label(ax, panel_label):
    if panel_label is None:
        return

    ax.text(
        0.015,
        0.965,
        panel_label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=18,
        fontweight="bold",
        color="white",
        bbox=dict(
            facecolor="black",
            edgecolor="none",
            alpha=0.65,
            pad=3.0,
        ),
        zorder=1000,
    )


def nonzero_abs_values(path):
    data = nib.load(path).get_fdata()
    values = np.abs(data[np.isfinite(data)])
    return values[values > 0]


def nice_ceil(value):
    """Round up to two significant figures (e.g. 0.0437 -> 0.044)."""
    if not np.isfinite(value) or value <= 0:
        return 0.01
    exponent = math.floor(math.log10(value)) - 1
    step = 10.0 ** exponent
    return float(round(math.ceil(value / step - 1e-9) * step, 12))


def resolve_vmax(setting, paths, percentile, label):
    """Return a numeric colour limit. setting is a number or "auto"."""
    if str(setting).strip().lower() != "auto":
        return float(setting)
    pooled = [nonzero_abs_values(p) for p in paths]
    pooled = np.concatenate(pooled) if pooled else np.array([])
    if pooled.size == 0:
        print(f"    \u26a0 {label}: no non-zero values for auto scale; using 0.01")
        return 0.01
    vmax = nice_ceil(float(np.percentile(pooled, percentile)))
    print(f"    \u2022 {label}: auto colour limit {vmax} "
          f"({percentile:g}th percentile of non-zero |values|)")
    return vmax


def audit_map(path, vmax, threshold, figure, row, tp):
    """Describe one map against its colour limit; returns a dict for the CSV."""
    values = nonzero_abs_values(path)
    shown = values[values >= threshold] if threshold else values
    n = int(shown.size)
    above = int((shown > vmax).sum()) if n else 0
    return {
        "figure": figure,
        "row": row,
        "timepoint": tp,
        "file": os.path.basename(path),
        "n_nonzero_shown": n,
        "max_abs": float(shown.max()) if n else 0.0,
        "p95_abs": float(np.percentile(shown, 95)) if n else 0.0,
        "p99_abs": float(np.percentile(shown, 99)) if n else 0.0,
        "colour_limit": float(vmax),
        "n_above_limit": above,
        "pct_above_limit": 100.0 * above / n if n else 0.0,
    }


def write_audit(rows, out_path):
    audit_path = out_path.rsplit(".", 1)[0] + "_colour_scale_audit.csv"
    if not rows:
        return
    with open(audit_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"    \u2713 Saved: {audit_path}")
    for r in rows:
        flag = "  <-- clipped" if r["n_above_limit"] else ""
        print(f"      {r['row']:<16} {r['timepoint']:<4} max={r['max_abs']:.4f} "
              f"p99={r['p99_abs']:.4f} limit={r['colour_limit']:.4f} "
              f"above={r['pct_above_limit']:.1f}%{flag}")


def any_clipped(rows, row_names=None):
    return any(
        r["n_above_limit"] > 0 and (row_names is None or r["row"] in row_names)
        for r in rows
    )


def get_data_abs_max(path):
    data = nib.load(path).get_fdata()

    if not np.isfinite(data).any():
        return 0.0

    return float(np.nanmax(np.abs(data)))


def get_data_max(path):
    data = nib.load(path).get_fdata()

    if not np.isfinite(data).any():
        return 0.0

    return float(np.nanmax(data))


def plot_cell_two_rows(
    fig,
    gs,
    row_top,
    col,
    stat_img,
    bg_img,
    cmap,
    vmax,
    threshold,
    sag_cuts,
    cor_cuts,
    ax_cuts,
    symmetric_cbar=False,
    panel_label=None,
):
    # For non-negative maps pin the lower colour limit to 0, so the image
    # colours match the 0-to-vmax colourbar drawn separately.
    extra = {} if symmetric_cbar else {"vmin": 0}
    ax_top = fig.add_subplot(gs[row_top, col])
    ax_top.set_facecolor("black")

    plotting.plot_stat_map(
        stat_img,
        bg_img=bg_img,
        axes=ax_top,
        display_mode="x",
        cut_coords=sag_cuts,
        colorbar=False,
        cmap=cmap,
        vmax=vmax,
        threshold=threshold,
        black_bg=True,
        annotate=False,
        draw_cross=False,
        symmetric_cbar=symmetric_cbar,
        **extra,
    )

    add_panel_label(ax_top, panel_label)

    ax_bot = fig.add_subplot(gs[row_top + 1, col])
    ax_bot.set_facecolor("black")

    plotting.plot_stat_map(
        stat_img,
        bg_img=bg_img,
        axes=ax_bot,
        display_mode="yz",
        cut_coords=[cor_cuts[1], ax_cuts[1]],
        colorbar=False,
        cmap=cmap,
        vmax=vmax,
        threshold=threshold,
        black_bg=True,
        annotate=False,
        draw_cross=False,
        symmetric_cbar=symmetric_cbar,
        **extra,
    )

    return ax_top, ax_bot


# ============================================================
# FIGURE 7: DISSOCIATION
# ============================================================

def create_dissociation_figure(
    tp_dirs,
    bg_img,
    out_path,
    sag_cuts,
    cor_cuts,
    ax_cuts,
    threshold,
    png_dpi,
    tiff_dpi,
    dissoc_vmax=0.20,
    pdf_dpi=600,
    save_pdf=True,
    auto_percentile=99.0,
    save_svg=True,
):
    print("\n  Creating Figure 7: Dissociation...")

    vols = {}
    global_max = 0.0

    for comp in DISSOC_COMPARISONS:
        for tp in TIMEPOINTS:
            path = find_volume_for_tp(
                tp_dirs,
                tp,
                DISSOC_PATTERN,
                code=comp["code"],
            )

            if path is None:
                print(f"    \u26a0 Missing: dissoc {comp['code']} {tp}")
                continue

            vols[(comp["label"], tp)] = path
            global_max = max(global_max, get_data_abs_max(path))

    if global_max == 0:
        print("    \u26a0 No valid dissociation volumes found. Skipping.")
        return False

    vmax = resolve_vmax(dissoc_vmax, list(vols.values()), auto_percentile, "Dissociation")
    print(f"    \u2022 Dissociation colour scale: {-vmax} to {vmax} (data max |value| = {global_max:.4f})")
    audit_rows = [
        audit_map(path, vmax, threshold, "dissociation", label, tp)
        for (label, tp), path in vols.items()
    ]
    write_audit(audit_rows, out_path)

    comparison_labels = [c["label"] for c in DISSOC_COMPARISONS]
    panel_label_map = {c["label"]: c["panel"] for c in DISSOC_COMPARISONS}

    nrows = len(comparison_labels)
    ncols = len(TIMEPOINTS)
    sub_per_row = 2

    fig = plt.figure(figsize=(18, 15), facecolor="white")

    gs = gridspec.GridSpec(
        nrows * sub_per_row,
        ncols,
        left=0.075,
        right=0.885,
        top=0.965,
        bottom=0.055,
        hspace=0.03,
        wspace=0.03,
    )

    row_label_axes = {}

    for i, comp_label in enumerate(comparison_labels):
        row_top = i * sub_per_row

        for j, tp in enumerate(TIMEPOINTS):
            key = (comp_label, tp)

            if key not in vols:
                continue

            plabel = panel_label_map[comp_label] if j == 0 else None

            ax_top, ax_bot = plot_cell_two_rows(
                fig=fig,
                gs=gs,
                row_top=row_top,
                col=j,
                stat_img=vols[key],
                bg_img=bg_img,
                cmap="RdBu_r",
                vmax=vmax,
                threshold=threshold,
                sag_cuts=sag_cuts,
                cor_cuts=cor_cuts,
                ax_cuts=ax_cuts,
                symmetric_cbar=True,
                panel_label=plabel,
            )

            if i == 0:
                ax_top.set_title(
                    TP_TITLES[tp],
                    fontsize=20,
                    fontweight="bold",
                    color="black",
                    pad=22,
                )

            if j == 0:
                row_label_axes[comp_label] = (ax_top, ax_bot)

    for comp_label, (ax_top, ax_bot) in row_label_axes.items():
        pos_top = ax_top.get_position()
        pos_bot = ax_bot.get_position()
        y_center = (pos_top.y1 + pos_bot.y0) / 2

        fig.text(
            0.045,
            y_center,
            comp_label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold",
            color="black",
        )
    add_shared_colorbar(
    fig,
    "RdBu_r",
    -vmax,
    vmax,
    r"$\Delta|\langle d\rangle| = |\langle d\rangle_A| - |\langle d\rangle_B|$",
    cbar_left=0.905,
    extend="both" if any_clipped(audit_rows) else "neither",
    )
    #add_shared_colorbar(
    #    fig,
    #    "RdBu_r",
    #    -vmax,
    #    vmax,
    #    "Dissociation (\u0394d)",
    #    cbar_left=0.905,
    #)

    save_figure(fig, out_path, png_dpi=png_dpi, tiff_dpi=tiff_dpi, pdf_dpi=pdf_dpi, save_pdf=save_pdf, save_svg=save_svg)
    plt.close(fig)
    return True


# ============================================================
# FIGURE 8: FOCALITY
# ============================================================

def create_focality_figure(
    tp_dirs,
    bg_img,
    out_path,
    sag_cuts,
    cor_cuts,
    ax_cuts,
    threshold,
    png_dpi,
    tiff_dpi,
    focality_vmax_by_metric=None,
    use_shared_focality_colorbar=False,
    shared_focality_vmax=None,
    focality_colorbar_mode=None,
    pdf_dpi=600,
    save_pdf=True,
    auto_percentile=99.0,
    save_svg=True,
):
    """
    Create the focality figure.

    focality_colorbar_mode controls colourbar layout:
      'per-metric'    : one colourbar per metric row (default, original).
      'voxel-grouped' : one shared colourbar across FA + FW-FA (same voxel
                        scale), plus a separate colourbar for FD (fixel scale).
                        Reflects the voxel/fixel distinction at the layout
                        level and reduces colourbar count from 3 to 2.
      'shared'        : one colourbar across all three metrics (only sensible
                        if FA, FW-FA, FD are all on the same scale).

    For backwards compatibility, use_shared_focality_colorbar=True overrides
    focality_colorbar_mode and forces 'shared' mode.
    """
    print("\n  Creating Figure 8: Focality...")

    # Resolve mode (backwards-compat: old bool overrides)
    if use_shared_focality_colorbar:
        focality_colorbar_mode = "shared"
    elif focality_colorbar_mode is None:
        focality_colorbar_mode = "per-metric"

    if focality_colorbar_mode not in {"per-metric", "voxel-grouped", "shared"}:
        raise ValueError(
            f"focality_colorbar_mode must be 'per-metric', 'voxel-grouped', or "
            f"'shared'; got {focality_colorbar_mode!r}"
        )

    print(f"    \u2022 Colourbar layout: {focality_colorbar_mode}")

    if focality_vmax_by_metric is None:
        focality_vmax_by_metric = {
            "FA": 0.20,
            "FW-FA": 0.20,
            "FD": 0.02,
        }

    vols = {}
    global_max = 0.0

    for metric in FOCALITY_METRICS:
        for tp in TIMEPOINTS:
            path = find_volume_for_tp(
                tp_dirs,
                tp,
                FOCALITY_PATTERN,
                metric=metric,
            )

            if path is None:
                print(f"    \u26a0 Missing: focality {metric} {tp}")
                continue

            vols[(metric, tp)] = path
            global_max = max(global_max, get_data_max(path))

    if global_max == 0:
        print("    \u26a0 No valid focality volumes found. Skipping.")
        return False

    # ---- Resolve any "auto" limits from the data ----
    def metric_paths(metrics):
        return [path for (m, _tp), path in vols.items() if m in metrics]

    resolved = dict(focality_vmax_by_metric)
    if focality_colorbar_mode == "voxel-grouped" and any(
        str(resolved.get(m)).lower() == "auto" for m in ("FA", "FW-FA")
    ):
        grouped = resolve_vmax("auto", metric_paths(("FA", "FW-FA")), auto_percentile, "FA + FW-FA")
        resolved["FA"] = resolved["FW-FA"] = grouped
    for metric in FOCALITY_METRICS:
        resolved[metric] = resolve_vmax(
            resolved.get(metric, 0.20), metric_paths((metric,)), auto_percentile, metric
        )
    focality_vmax_by_metric = resolved

    # ---- Determine the shared vmax (only used in 'shared' mode) ----
    final_shared_vmax = None
    if focality_colorbar_mode == "shared":
        if shared_focality_vmax is not None and str(shared_focality_vmax).lower() == "auto":
            final_shared_vmax = resolve_vmax("auto", list(vols.values()), auto_percentile, "Shared focality")
        elif shared_focality_vmax is not None:
            final_shared_vmax = float(shared_focality_vmax)
            print(f"    \u2022 Shared focality colour scale: 0 to {final_shared_vmax} (manual)")
        else:
            # Auto-detect from data: round up to nearest 0.01
            final_shared_vmax = float(np.ceil(global_max * 100) / 100)
            if final_shared_vmax == 0:
                final_shared_vmax = 0.01
            print(f"    \u2022 Shared focality colour scale: 0 to {final_shared_vmax} (auto from data max={global_max:.4f})")

    # ---- Determine the voxel-grouped vmax (only used in 'voxel-grouped' mode) ----
    voxel_grouped_vmax = None
    if focality_colorbar_mode == "voxel-grouped":
        voxel_grouped_vmax = max(
            float(focality_vmax_by_metric.get("FA", 0.20)),
            float(focality_vmax_by_metric.get("FW-FA", 0.20)),
        )
        print(f"    \u2022 Voxel-grouped (FA + FW-FA) colour scale: 0 to {voxel_grouped_vmax}")
        print(f"    \u2022 FD colour scale: 0 to {float(focality_vmax_by_metric.get('FD', 0.02))}")

    def plotted_vmax(metric):
        if focality_colorbar_mode == "shared":
            return final_shared_vmax
        if focality_colorbar_mode == "voxel-grouped" and metric in ("FA", "FW-FA"):
            return voxel_grouped_vmax
        return float(focality_vmax_by_metric.get(metric, 0.20))

    audit_rows = [
        audit_map(path, plotted_vmax(metric), threshold, "focality", metric, tp)
        for (metric, tp), path in vols.items()
    ]
    write_audit(audit_rows, out_path)

    def extend_for(metrics=None):
        return "max" if any_clipped(audit_rows, metrics) else "neither"

    nrows = len(FOCALITY_METRICS)
    ncols = len(TIMEPOINTS)
    sub_per_row = 2

    fig = plt.figure(figsize=(18, 15), facecolor="white")

   # fig.suptitle(
   #     "Spatial Concentration of Suprathreshold Group Effects",
   #     fontsize=19,
   #     fontweight="bold",
   #     color="black",
   #     y=0.975,
   # )

    # Leave more right margin when using row-specific or grouped colourbars.
    # 'shared' mode is the only one that needs less right margin (single bar).
    if focality_colorbar_mode == "shared":
        right_margin = 0.885
        gs_left = 0.075
    else:
        right_margin = 0.875
        gs_left = 0.105

    gs = gridspec.GridSpec(
        nrows * sub_per_row,
        ncols,
        left=gs_left,
        right=right_margin,
        top=0.965,
        bottom=0.055,
        hspace=0.03,
        wspace=0.03,
    )

    row_label_axes = {}

    for i, metric in enumerate(FOCALITY_METRICS):
        row_top = i * sub_per_row

        if focality_colorbar_mode == "shared":
            metric_vmax = final_shared_vmax
        elif focality_colorbar_mode == "voxel-grouped":
            if metric in ("FA", "FW-FA"):
                metric_vmax = voxel_grouped_vmax
            else:
                metric_vmax = float(focality_vmax_by_metric.get(metric, 0.20))
        else:  # 'per-metric'
            metric_vmax = float(focality_vmax_by_metric.get(metric, 0.20))
            print(f"    \u2022 {metric} weighted focality colour scale: 0 to {metric_vmax}")

        for j, tp in enumerate(TIMEPOINTS):
            key = (metric, tp)

            if key not in vols:
                continue

            plabel = FOCALITY_PANEL_LABELS.get(metric) if j == 0 else None

            ax_top, ax_bot = plot_cell_two_rows(
                fig=fig,
                gs=gs,
                row_top=row_top,
                col=j,
                stat_img=vols[key],
                bg_img=bg_img,
                cmap="YlOrRd",
                vmax=metric_vmax,
                threshold=threshold,
                sag_cuts=sag_cuts,
                cor_cuts=cor_cuts,
                ax_cuts=ax_cuts,
                symmetric_cbar=False,
                panel_label=plabel,
            )

            if i == 0:
                ax_top.set_title(
                    TP_TITLES[tp],
                    fontsize=20,
                    fontweight="bold",
                    color="black",
                    pad=22,
                )

            if j == 0:
                row_label_axes[metric] = (i, ax_top, ax_bot)

    for metric, (i, ax_top, ax_bot) in row_label_axes.items():
        pos_top = ax_top.get_position()
        pos_bot = ax_bot.get_position()
        y_center = (pos_top.y1 + pos_bot.y0) / 2

        fig.text(
            0.045 if focality_colorbar_mode == "shared" else 0.075,
            y_center,
            metric,
            rotation=90,
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold",
            color="black",
        )

        # Per-metric colourbars only when in 'per-metric' mode
        if focality_colorbar_mode == "per-metric":
            metric_vmax = float(focality_vmax_by_metric.get(metric, 0.20))

            add_row_colorbar(
                fig,
                "YlOrRd",
                0,
                metric_vmax,
                FOCALITY_CBAR_LABELS.get(metric, f"{metric}\nfocality\nindex"),
                ax_top,
                ax_bot,
                cbar_left=0.902,
                extend=extend_for({metric}),
            )

    # Voxel-grouped: one colourbar spanning FA + FW-FA rows, one for FD row.
    # Uses max(FA vmax, FW-FA vmax) for the voxel-metric bar so neither metric
    # gets clipped if the user has set them differently.
    if focality_colorbar_mode == "voxel-grouped":
        voxel_vmax = max(
            float(focality_vmax_by_metric.get("FA", 0.20)),
            float(focality_vmax_by_metric.get("FW-FA", 0.20)),
        )
        fd_vmax = float(focality_vmax_by_metric.get("FD", 0.02))

        # Anchor the voxel bar from the top of the FA row to the bottom of the
        # FW-FA row. add_row_colorbar accepts any (ax_top, ax_bot) pair, so we
        # reuse it for the multi-row span.
        if "FA" in row_label_axes and "FW-FA" in row_label_axes:
            _, ax_top_fa, _ = row_label_axes["FA"]
            _, _, ax_bot_fwfa = row_label_axes["FW-FA"]
            add_row_colorbar(
                fig,
                "YlOrRd",
                0,
                voxel_vmax,
                "FA / FW-FA\nfocality\nindex\n(voxel scale)",
                ax_top_fa,
                ax_bot_fwfa,
                cbar_left=0.902,
                extend=extend_for({"FA", "FW-FA"}),
            )

        if "FD" in row_label_axes:
            _, ax_top_fd, ax_bot_fd = row_label_axes["FD"]
            add_row_colorbar(
                fig,
                "YlOrRd",
                0,
                fd_vmax,
                "FD\nfocality\nindex\n(fixel scale)",
                ax_top_fd,
                ax_bot_fd,
                cbar_left=0.902,
                extend=extend_for({"FD"}),
            )

    # Shared colourbar (one bar across all three metrics)
    if focality_colorbar_mode == "shared":
        add_shared_colorbar(
            fig,
            "YlOrRd",
            0,
            final_shared_vmax,
            "Focality Index",
            cbar_left=0.905,
            extend=extend_for(),
        )

    save_figure(fig, out_path, png_dpi=png_dpi, tiff_dpi=tiff_dpi, pdf_dpi=pdf_dpi, save_pdf=save_pdf, save_svg=save_svg)
    plt.close(fig)
    return True


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Plot dissociation/focality NIfTI volumes on MNI152 T1"
    )

    parser.add_argument(
        "--auto-paths",
        action="store_true",
        help="Infer per-timepoint overlay directories from --template-root.",
    )

    parser.add_argument(
        "--template-root",
        default="/path/to/mTBI_Trondheim",
    )

    parser.add_argument(
        "--overlay-subdir",
        default="group_effect_overlay_maps_MRupdate",
        help="Subfolder under each timepoint's JHU_space containing overlay NIfTIs.",
    )

    parser.add_argument("--tp00-dir", default=None)
    parser.add_argument("--tp03-dir", default=None)
    parser.add_argument("--tp12-dir", default=None)

    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output figure directory. Default: <template-root>/figures_group_effect_overlays_MRupdate",
    )

    parser.add_argument(
        "--only",
        choices=["both", "dissociation", "focality"],
        default="both",
    )

    parser.add_argument("--template", default=None)

    parser.add_argument("--sag-cuts", nargs="+", type=float, default=[-25, 0, 25])
    parser.add_argument("--cor-cuts", nargs="+", type=float, default=[-25, 0, 25])
    parser.add_argument("--ax-cuts", nargs="+", type=float, default=[5, 25, 45])

    parser.add_argument("--dissoc-threshold", type=float, default=0.005)
    parser.add_argument("--focality-threshold", type=float, default=0.001)

    parser.add_argument(
        "--dissoc-vmax",
        type=str,
        default="0.20",
        help="Symmetric dissociation colourbar limit. Number or auto. Default: +/-0.20.",
    )

    parser.add_argument(
        "--focality-vmax-fa",
        type=str,
        default="0.20",
        help="FA weighted focality colourbar max (per-metric mode). Number or auto. Default: 0.20.",
    )

    parser.add_argument(
        "--focality-vmax-fwfa",
        type=str,
        default="0.20",
        help="FW-FA weighted focality colourbar max (per-metric mode). Number or auto. Default: 0.20.",
    )

    parser.add_argument(
        "--focality-vmax-fd",
        type=str,
        default="0.02",
        help="FD weighted focality colourbar max (per-metric mode). Number or auto. Default: 0.02.",
    )

    parser.add_argument(
        "--focality-colorbar-mode",
        choices=["per-metric", "voxel-grouped", "shared"],
        default="per-metric",
        help=(
            "Focality colourbar layout. "
            "'per-metric' (default): one colourbar per metric row. "
            "'voxel-grouped': one colourbar across FA+FW-FA (voxel scale) plus "
            "a separate one for FD (fixel scale) -- recommended when FA and "
            "FW-FA share the same vmax. "
            "'shared': one colourbar across all three metrics."
        ),
    )

    parser.add_argument(
        "--shared-focality-colorbar",
        action="store_true",
        help=(
            "DEPRECATED — kept for backwards compatibility. Equivalent to "
            "--focality-colorbar-mode shared."
        ),
    )

    parser.add_argument(
        "--auto-percentile",
        type=float,
        default=99.0,
        help='Percentile of non-zero |values| used when a colour limit is "auto". Default: 99.',
    )

    parser.add_argument(
        "--shared-focality-vmax",
        type=str,
        default=None,
        help=(
            "Shared focality colourbar max. "
            "Only used when colourbar mode is 'shared'. "
            "If omitted, auto-detected from data."
        ),
    )

    parser.add_argument("--png-dpi", type=int, default=300)
    parser.add_argument("--tiff-dpi", type=int, default=600)
    parser.add_argument(
        "--pdf-dpi",
        type=int,
        default=600,
        help="Resolution of the raster brain slices embedded in the PDF. Default: 600.",
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Skip PDF output (PNG and TIFF are always written).",
    )
    parser.add_argument(
        "--no-svg",
        action="store_true",
        help="Skip SVG output.",
    )

    args = parser.parse_args()

    if args.auto_paths:
        tp_dirs = infer_tp_dirs(
            template_root=args.template_root,
            overlay_subdir=args.overlay_subdir,
        )
    else:
        tp_dirs = {
            "72h": args.tp00_dir,
            "3m": args.tp03_dir,
            "12m": args.tp12_dir,
        }

    if args.out_dir is None:
        args.out_dir = os.path.join(
            args.template_root,
            "figures_group_effect_overlays_MRupdate",
        )

    os.makedirs(args.out_dir, exist_ok=True)

    print("=== PATH DEBUG ===")
    for tp in TIMEPOINTS:
        print(f"{tp:>4} dir : {tp_dirs.get(tp)}")
    print(f"out_dir : {args.out_dir}")
    print(f"only    : {args.only}")
    print(f"focality_colorbar_mode   : {args.focality_colorbar_mode}")
    print(f"shared_focality_colorbar : {args.shared_focality_colorbar}")
    print(f"shared_focality_vmax     : {args.shared_focality_vmax}")
    print(f"pdf output               : {not args.no_pdf} (dpi {args.pdf_dpi})")
    print(f"svg output               : {not args.no_svg}")
    print("==================")

    for tp, d in tp_dirs.items():
        if not d:
            raise SystemExit(
                f"Missing directory for {tp}. Use --auto-paths or provide "
                f"--tp00-dir / --tp03-dir / --tp12-dir."
            )

        if not os.path.isdir(d):
            raise SystemExit(f"Directory for {tp} not found: {d}")

    if args.template:
        bg_img = args.template
        print(f"Using custom template: {bg_img}")
    else:
        bg_img = datasets.load_mni152_template(resolution=1)
        print("Using nilearn MNI152 1mm template")

    for tp, d in tp_dirs.items():
        nii_files = [f for f in os.listdir(d) if f.endswith(".nii.gz")]
        print(f"Found {len(nii_files)} NIfTI files for {tp}: {d}")

    wrote_any = False

    if args.only in ["both", "dissociation"]:
        wrote = create_dissociation_figure(
            tp_dirs=tp_dirs,
            bg_img=bg_img,
            out_path=os.path.join(args.out_dir, "Figure7_dissociation_3x3.png"),
            sag_cuts=args.sag_cuts,
            cor_cuts=args.cor_cuts,
            ax_cuts=args.ax_cuts,
            threshold=args.dissoc_threshold,
            png_dpi=args.png_dpi,
            tiff_dpi=args.tiff_dpi,
            dissoc_vmax=args.dissoc_vmax,
            pdf_dpi=args.pdf_dpi,
            save_pdf=not args.no_pdf,
            auto_percentile=args.auto_percentile,
            save_svg=not args.no_svg,
        )
        wrote_any = wrote_any or wrote

    if args.only in ["both", "focality"]:
        wrote = create_focality_figure(
            tp_dirs=tp_dirs,
            bg_img=bg_img,
            out_path=os.path.join(args.out_dir, "Figure8_focality_3x3.png"),
            sag_cuts=args.sag_cuts,
            cor_cuts=args.cor_cuts,
            ax_cuts=args.ax_cuts,
            threshold=args.focality_threshold,
            png_dpi=args.png_dpi,
            tiff_dpi=args.tiff_dpi,
            focality_vmax_by_metric={
                "FA": args.focality_vmax_fa,
                "FW-FA": args.focality_vmax_fwfa,
                "FD": args.focality_vmax_fd,
            },
            use_shared_focality_colorbar=args.shared_focality_colorbar,
            shared_focality_vmax=args.shared_focality_vmax,
            focality_colorbar_mode=args.focality_colorbar_mode,
            pdf_dpi=args.pdf_dpi,
            save_pdf=not args.no_pdf,
            auto_percentile=args.auto_percentile,
            save_svg=not args.no_svg,
        )
        wrote_any = wrote_any or wrote

    if not wrote_any:
        print("\n\u26a0 No figures were generated. Check filenames in the timepoint overlay folders.")
    else:
        print("\n\u2713 COMPLETE!")
        print(f"  Outputs written to: {args.out_dir}")


if __name__ == "__main__":
    main()