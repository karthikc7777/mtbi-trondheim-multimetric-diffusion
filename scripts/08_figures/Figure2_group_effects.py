#!/usr/bin/env python3
"""
Figure 2 (manuscript): cross-sectional group effects at 72 hours and the
relative temporal effect-size profile across diffusion metrics.

Layout:
  Top row (A, B, C): ROI-level summaries of suprathreshold element-wise
                     Cohen's d (Controls - mTBI) at 72 hours for FA, FW-FA, FD.
                     Descriptive point estimates only: no intervals are drawn
                     (use --show-intervals to restore the approximate
                     element-wise intervals of earlier versions).
  Bottom row (D):    % change in mean |d| relative to 72 hours, all metrics.

python Figure2_group_effects.py --auto-paths --save-tiff --tiff-dpi 600
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # Embed TrueType fonts in vector PDF.
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec


# ---------------------------------------------------------------------------
# Shared colour palette (Okabe-Ito)
# ---------------------------------------------------------------------------
COLOUR_CONTROLS_HIGHER = "#E69F00"
COLOUR_MTBI_HIGHER     = "#0072B2"
COLOUR_CI              = "0.20"
COLOUR_THRESHOLD       = "0.35"
COLOUR_MISSING         = "0.75"

METRIC_COLOR_BASE = {
    "FA":   "#0072B2",
    "FWFA": "#E69F00",
    "FD":   "#009E73",
    "MD":   "#D55E00",
    "FWMD": "#CC79A7",
}
METRIC_LABELS = {
    "FA": "FA", "FWFA": "FW-FA", "FD": "FD",
    "MD": "MD", "FWMD": "FW-MD",
}
ANISOTROPY_METRICS  = ["FA", "FWFA", "FD"]
DIFFUSIVITY_METRICS = ["MD", "FWMD"]

METRIC_NORM_MAP = {
    "FA": "FA", "MD": "MD",
    "FA_fwe": "FWFA", "MD_fwe": "FWMD",
    "FD": "FD",
    "FWFA": "FWFA", "FW-FA": "FWFA",
    "FWMD": "FWMD", "FW-MD": "FWMD",
}

TP_FOLDERS = {
    "72h": "00-admission",
    "3m":  "03-months",
    "12m": "12-months",
}
JHU_SUBPATH = "template_space/fod_template/JHU_space"
VOXEL_FILE  = "group_effect_summary_voxels_gt0p20_MRupdate.csv"
FWE_FILE    = "group_effect_summary_voxels_fwe_gt0p20_MRupdate.csv"
FIXEL_FILE  = "group_effect_summary_fixels_gt0p20_FD_FAreg_MRupdate.csv"

TP_ORDER  = ["72h", "3m", "12m"]
TP_LABELS = {"72h": "72 hours", "3m": "3 months", "12m": "12 months"}


# ===========================================================================
# ROI label prettifier
# ===========================================================================
def prettify_roi(roi: str) -> str:
    roi = str(roi).strip()
    mapping = {
        "ML_r": "Medial lemniscus R", "ML_l": "Medial lemniscus L",
        "ACR_r": "Anterior corona radiata R", "ACR_l": "Anterior corona radiata L",
        "PTR_r": "Posterior thalamic radiation R", "PTR_l": "Posterior thalamic radiation L",
        "PCR_r": "Posterior corona radiata R", "PCR_l": "Posterior corona radiata L",
        "ALIC_r": "Anterior limb IC R", "ALIC_l": "Anterior limb IC L",
        "PLIC_r": "Posterior limb IC R", "PLIC_l": "Posterior limb IC L",
        "RLIC_r": "Retrolenticular IC R", "RLIC_l": "Retrolenticular IC L",
        "SS_r": "Sagittal stratum R", "SS_l": "Sagittal stratum L",
        "SCP_r": "Superior cerebellar peduncle R", "SCP_l": "Superior cerebellar peduncle L",
        "ICP_r": "Inferior cerebellar peduncle R", "ICP_l": "Inferior cerebellar peduncle L",
        "MCP": "Middle cerebellar peduncle",
        "CST_r": "Corticospinal tract R", "CST_l": "Corticospinal tract L",
        "CP_r": "Cerebral peduncle R", "CP_l": "Cerebral peduncle L",
        "UF_r": "Uncinate fasciculus R", "UF_l": "Uncinate fasciculus L",
        "SLF_r": "Superior longitudinal fasciculus R", "SLF_l": "Superior longitudinal fasciculus L",
        "SFOF_r": "Superior fronto-occipital fasciculus R", "SFOF_l": "Superior fronto-occipital fasciculus L",
        "EC_r": "External capsule R", "EC_l": "External capsule L",
        "SCR_r": "Superior corona radiata R", "SCR_l": "Superior corona radiata L",
        "genu_CC": "Genu CC", "body_CC": "Body CC", "splenium_CC": "Splenium CC",
        "Fx": "Fornix",
        "Cingulum_hippocampus_r": "Cingulum hippocampus R",
        "Cingulum_hippocampus_l": "Cingulum hippocampus L",
        "Cingulum_cingulate_gyrus_r": "Cingulum cingulate R",
        "Cingulum_cingulate_gyrus_l": "Cingulum cingulate L",
    }
    return mapping.get(roi, roi.replace("_", " "))


# ===========================================================================
# Forest plot data loading helpers
# ===========================================================================
def _infer_n_column(df):
    for c in ["n_total_vox", "n_total_fixels", "n_total", "n"]:
        if c in df.columns:
            return c
    return None


def _standardise_effect_column(df, csv_path):
    df = df.copy()
    if "mean_d_gt" in df.columns:
        return df
    for fallback in ["mean_signed_d", "mean_d", "d"]:
        if fallback in df.columns:
            df["mean_d_gt"] = df[fallback]
            return df
    raise SystemExit(f"{csv_path}: no recognised effect column found.")


def load_metric_df(csv_path: str, metric_name: Optional[str]) -> pd.DataFrame:
    if not os.path.isfile(csv_path):
        raise SystemExit(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df["roi"] = df["roi"].astype(str).str.strip()
    df = _standardise_effect_column(df, csv_path)
    if "metric" in df.columns and metric_name is not None:
        df = df[df["metric"].astype(str) == metric_name].copy()
    df["mean_d_gt"] = pd.to_numeric(df["mean_d_gt"], errors="coerce")
    return df


def add_ci(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if {"ci_low", "ci_high"}.issubset(df.columns):
        return df
    if {"lower_d_gt", "upper_d_gt"}.issubset(df.columns):
        df["ci_low"] = df["lower_d_gt"]
        df["ci_high"] = df["upper_d_gt"]
        return df
    if "sd_d_gt" not in df.columns:
        df["ci_low"] = df["mean_d_gt"] - 0.1
        df["ci_high"] = df["mean_d_gt"] + 0.1
        return df
    ncol = _infer_n_column(df)
    if ncol is None:
        df["ci_low"] = df["mean_d_gt"] - 0.1
        df["ci_high"] = df["mean_d_gt"] + 0.1
        return df
    n_eff = pd.to_numeric(df[ncol], errors="coerce").fillna(1).clip(lower=1).astype(float)
    sd = pd.to_numeric(df["sd_d_gt"], errors="coerce")
    se = sd / np.sqrt(n_eff)
    df["ci_low"]  = df["mean_d_gt"] - 1.96 * se
    df["ci_high"] = df["mean_d_gt"] + 1.96 * se
    return df


def filter_by_threshold_union(df_fa, df_fwfa, df_fd, thr):
    all_df = pd.concat(
        [df_fa[["roi", "mean_d_gt"]], df_fwfa[["roi", "mean_d_gt"]],
         df_fd[["roi", "mean_d_gt"]]],
        ignore_index=True,
    )
    keep = (all_df.assign(abs_d=lambda x: x["mean_d_gt"].abs())
            .groupby("roi")["abs_d"].max())
    keep_rois = keep[keep > thr].index.tolist()
    return (df_fa[df_fa["roi"].isin(keep_rois)].copy(),
            df_fwfa[df_fwfa["roi"].isin(keep_rois)].copy(),
            df_fd[df_fd["roi"].isin(keep_rois)].copy())


def get_roi_order(df_fa, df_fwfa, df_fd) -> list:
    tmp = df_fa.copy()
    tmp["abs_d"] = tmp["mean_d_gt"].abs()
    tmp["direction_group"] = np.where(tmp["mean_d_gt"] >= 0, 0, 1)
    tmp = tmp.sort_values(["direction_group", "abs_d"], ascending=[True, False])
    order = tmp["roi"].tolist()
    all_rois = set(df_fa["roi"]) | set(df_fwfa["roi"]) | set(df_fd["roi"])
    missing = [r for r in all_rois if r not in order]
    if missing:
        extra = pd.concat([
            df_fwfa[df_fwfa["roi"].isin(missing)][["roi", "mean_d_gt"]],
            df_fd[df_fd["roi"].isin(missing)][["roi", "mean_d_gt"]],
        ], ignore_index=True)
        extra_order = (extra.assign(abs_d=lambda x: x["mean_d_gt"].abs())
                       .groupby("roi")["abs_d"].max()
                       .sort_values(ascending=False).index.tolist())
        order.extend(extra_order)
    return order


def align_to_order(df, roi_order):
    df = df.copy().drop_duplicates(subset=["roi"], keep="first")
    return df.set_index("roi").reindex(roi_order).reset_index()


# ===========================================================================
# Forest panel plotter
# ===========================================================================
def plot_forest_panel(ax, df, subtitle, xlim, panel_label,
                      show_ylabels=True, y_font=9, x_tick_font=10,
                      subtitle_font=12, show_intervals=False):
    y = np.arange(len(df))
    for i, r in enumerate(df.itertuples(index=False)):
        m  = getattr(r, "mean_d_gt", np.nan)
        lo = getattr(r, "ci_low",    np.nan)
        hi = getattr(r, "ci_high",   np.nan)
        if pd.isna(m):
            ax.plot(0, i, marker="x", color=COLOUR_MISSING, markersize=4, zorder=4)
            continue
        if pd.isna(lo) or pd.isna(hi):
            lo = hi = m
        colour = COLOUR_CONTROLS_HIGHER if m > 0 else COLOUR_MTBI_HIGHER
        ax.barh(i, m, color=colour, height=0.62, alpha=0.90,
                edgecolor="white", linewidth=0.4, zorder=2)
        if show_intervals:
            ax.plot([lo, hi], [i, i], color=COLOUR_CI, lw=1.0, zorder=3)
        ax.plot(m, i, "o", color="black", markersize=2.8, zorder=4)

    ax.axvline(0,    color="black",          lw=1.2,  zorder=1)
    ax.axvline( 0.2, color=COLOUR_THRESHOLD, lw=1.0,  linestyle="--", zorder=1)
    ax.axvline(-0.2, color=COLOUR_THRESHOLD, lw=1.0,  linestyle="--", zorder=1)
    ax.set_xlim(*xlim)
    ax.set_title(subtitle, fontsize=subtitle_font, fontweight="bold", pad=8)
    if panel_label:
        ax.text(-0.10, 1.01, panel_label, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=subtitle_font, fontweight="bold")
    ax.set_yticks(y)
    if show_ylabels:
        ax.set_yticklabels([prettify_roi(r) for r in df["roi"].tolist()],
                           fontsize=y_font)
        ax.tick_params(axis="y", labelleft=True, pad=2, length=0)
    else:
        ax.tick_params(axis="y", labelleft=False, length=0)
    ax.invert_yaxis()
    ax.tick_params(axis="x", labelsize=x_tick_font, pad=6)
    # No vertical x-grid: avoids competing with the dashed |d| = 0.20 thresholds.
    ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.20)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ===========================================================================
# Bar chart helpers
# ===========================================================================
def lighten(hex_color, factor=0.50):
    hex_color = hex_color.lstrip("#")
    r, g, b = [int(hex_color[i:i+2], 16) for i in (0, 2, 4)]
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"


def load_bar_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[warn] not found: {path}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if "n_pos_gt" not in df.columns or "n_neg_gt" not in df.columns:
        print(f"[warn] missing n_pos_gt/n_neg_gt in {path.name}")
        return pd.DataFrame()
    df["metric_norm"] = df["metric"].map(
        lambda x: METRIC_NORM_MAP.get(str(x).strip(), str(x).strip())
    )
    df["n_pos"] = pd.to_numeric(df["n_pos_gt"], errors="coerce").fillna(0)
    df["n_neg"] = pd.to_numeric(df["n_neg_gt"], errors="coerce").fillna(0)
    # Fix for fixel files where n_pos_gt/n_neg_gt are all zero
    pos_neg_empty = ((df["n_pos"] == 0) & (df["n_neg"] == 0)).all()
    if pos_neg_empty:
        print(f"[info] {path.name}: n_pos_gt/n_neg_gt all zero — "
              f"inferring direction from mean_d_gt sign")
        count_col = next(
            (c for c in df.columns if "|d|>0.20" in c and c.startswith("n_")), None
        )
        if count_col:
            total  = pd.to_numeric(df[count_col], errors="coerce").fillna(0)
            mean_d = pd.to_numeric(df.get("mean_d_gt", 0), errors="coerce").fillna(0)
            df["n_pos"] = total.where(mean_d >= 0, 0)
            df["n_neg"] = total.where(mean_d <  0, 0)
    print(f"[info] bar data: {path.name}: {len(df)} rows, "
          f"metrics={df['metric_norm'].unique().tolist()}")
    extra = [c for c in ["mean_abs_d_gt", "mean_d_gt"] if c in df.columns]
    return df[["roi", "metric_norm", "n_pos", "n_neg"] + extra].copy()


def load_bar_all(root: Path, args=None) -> pd.DataFrame:
    frames = []
    fixel_overrides = {
        "72h": getattr(args, "fixel_72h", None) if args else None,
        "3m":  getattr(args, "fixel_3m",  None) if args else None,
        "12m": getattr(args, "fixel_12m", None) if args else None,
    }
    for tp in TP_ORDER:
        base = root / TP_FOLDERS[tp] / JHU_SUBPATH
        for fname in [VOXEL_FILE, FWE_FILE]:
            df = load_bar_file(base / fname)
            if not df.empty:
                df["tp"] = tp
                frames.append(df)
        fixel_path = fixel_overrides.get(tp) or (base / FIXEL_FILE)
        df = load_bar_file(fixel_path)
        if not df.empty:
            df["tp"] = tp
            frames.append(df)
    if not frames:
        raise RuntimeError("No bar chart data loaded.")
    return pd.concat(frames, ignore_index=True)


def compute_bar_counts(all_data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (metric, tp), grp in all_data.groupby(["metric_norm", "tp"]):
        rows.append({
            "metric":       metric,
            "tp":           tp,
            "n_rois_total": grp["roi"].nunique(),
            "n_rois_pos":   int((grp["n_pos"] > 0).sum()),
            "n_rois_neg":   int((grp["n_neg"] > 0).sum()),
        })
    return pd.DataFrame(rows)


def compute_mean_abs_d(all_data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (metric, tp), grp in all_data.groupby(["metric_norm", "tp"]):
        if "mean_abs_d_gt" in grp.columns and grp["mean_abs_d_gt"].notna().any():
            val = grp["mean_abs_d_gt"].mean()
        elif "mean_d_gt" in grp.columns and grp["mean_d_gt"].notna().any():
            val = grp["mean_d_gt"].abs().mean()
        else:
            val = np.nan
        rows.append({"metric": metric, "tp": tp, "mean_abs_d": val})
    return pd.DataFrame(rows)


def plot_line_panel(ax, mean_d_data: pd.DataFrame, metrics: list,
                   mode: str = "pct", annotate: bool = False,
                   show_legend: bool = False):
    x      = np.arange(len(TP_ORDER))
    sym    = {"FA": "o", "FWFA": "s", "FD": "^", "MD": "D", "FWMD": "P"}
    aniso  = {"FA", "FWFA", "FD"}
    avail  = mean_d_data["metric"].unique()

    vals = {}
    for metric in metrics:
        if metric not in avail:
            continue
        sub = (mean_d_data[mean_d_data["metric"].eq(metric)]
               .set_index("tp").reindex(TP_ORDER))
        vals[metric] = sub["mean_abs_d"].values.astype(float)
    if not vals:
        return

    # ------------------------------------------------------------------
    # MODE: pct
    # ------------------------------------------------------------------
    if mode == "pct":
        ax.axhline(0, color="0.30", linewidth=1.4, zorder=2, linestyle="-")

        for metric, ys in vals.items():
            color  = METRIC_COLOR_BASE.get(metric, "#999999")
            label  = METRIC_LABELS.get(metric, metric)
            marker = sym.get(metric, "o")
            ls, lw = ("-", 2.8) if metric in aniso else ("--", 2.2)
            base   = ys[0]
            if np.isnan(base) or base == 0:
                continue
            pct = (ys - base) / base * 100
            # No translucent halo; retain only the actual metric trajectory.
            ax.plot(x, pct, color=color, marker=marker, markersize=6.5,
                    linewidth=lw, linestyle=ls, zorder=3,
                    label=label, markeredgecolor="white",
                    markeredgewidth=0.8)
            if annotate:
                for xi2, pi in zip(x, pct):
                    if np.isfinite(pi):
                        ax.annotate(
                            f"{pi:+.1f}%", (xi2, pi),
                            textcoords="offset points",
                            xytext=(0, 7 if pi >= 0 else -14),
                            ha="center",
                            va="bottom" if pi >= 0 else "top",
                            fontsize=7.5, color=color, fontweight="bold")

        ax.set_ylabel("Change relative to 72 h (%)", fontsize=16)
        ax.set_ylim(-12, 22)

    # ------------------------------------------------------------------
    # MODE: dual
    # ------------------------------------------------------------------
    elif mode == "dual":
        ax2 = ax.twinx()

        for metric, ys in vals.items():
            color  = METRIC_COLOR_BASE.get(metric, "#999999")
            label  = METRIC_LABELS.get(metric, metric)
            marker = sym.get(metric, "o")
            if metric in aniso:
                ax.plot(x, ys, color=color, linewidth=5.5,
                        linestyle="-", alpha=0.12, zorder=2)
                ax.plot(x, ys, color=color, marker=marker, markersize=9,
                        linewidth=2.8, linestyle="-", zorder=4,
                        label=label, markeredgecolor="white",
                        markeredgewidth=0.8)
            else:
                ax2.plot(x, ys, color=color, linewidth=4.5,
                         linestyle="--", alpha=0.12, zorder=2)
                ax2.plot(x, ys, color=color, marker=marker, markersize=9,
                         linewidth=2.2, linestyle="--", zorder=3,
                         label=label, markeredgecolor="white",
                         markeredgewidth=0.8)

        ax.spines["top"].set_visible(False)
        ax2.spines["top"].set_visible(False)
        ax.spines["left"].set_color("#0072B2")
        ax.spines["left"].set_linewidth(1.8)
        ax2.spines["right"].set_color("#D55E00")
        ax2.spines["right"].set_linewidth(1.8)

        ax.set_ylabel(
            "Mean |Cohen\u2019s $d$|\n(FA, FW-FA, FD)",
            fontsize=16, color="#0072B2", labelpad=10
        )
        ax.tick_params(axis="y", labelsize=12, colors="#0072B2", pad=2)

        ax2.set_ylabel(
            "Mean |Cohen\u2019s $d$|\n(MD, FW-MD)",
            fontsize=16, color="#D55E00",
            rotation=270, labelpad=40
        )
        ax2.tick_params(axis="y", labelsize=12, colors="#D55E00", pad=2)
        ax2.grid(False)

        if show_legend:
            aniso_h = [Line2D([0],[0], color=METRIC_COLOR_BASE[m],
                              marker=sym[m], linewidth=2.5, linestyle="-",
                              markeredgecolor="white", markeredgewidth=0.8,
                              label=METRIC_LABELS[m])
                       for m in ["FA","FWFA","FD"] if m in vals]
            diff_h  = [Line2D([0],[0], color=METRIC_COLOR_BASE[m],
                              marker=sym[m], linewidth=2.0, linestyle="--",
                              markeredgecolor="white", markeredgewidth=0.8,
                              label=METRIC_LABELS[m])
                       for m in ["MD","FWMD"] if m in vals]
            from matplotlib.patches import Patch as MPatch
            legend_elems = (
                [MPatch(facecolor="none", edgecolor="none",
                        label="\u2014 FA, FW-FA, FD")] + aniso_h +
                [MPatch(facecolor="none", edgecolor="none",
                        label="\u2013 \u2013 Diffusivity")] + diff_h
            )
            ax.legend(handles=legend_elems, loc="upper right",
                      bbox_to_anchor=(1.015, 0.26),
                      bbox_transform=ax.get_figure().transFigure,
                      borderaxespad=0,
                      frameon=True, framealpha=0.93, edgecolor="0.82",
                      fontsize=14, ncol=1,
                      title="Metric", title_fontsize=14)

    # ------------------------------------------------------------------
    # Common formatting
    # ------------------------------------------------------------------
    ax.set_xticks(np.arange(len(TP_ORDER)))
    ax.set_xticklabels([TP_LABELS[tp] for tp in TP_ORDER], fontsize=14)
    ax.set_xlim(-0.35, len(TP_ORDER) - 0.65)
    ax.tick_params(axis="y", labelsize=14)
    ax.tick_params(axis="x", labelsize=14)
    ax.grid(True, axis="y", alpha=0.30, linestyle=":", zorder=0,
            linewidth=0.9, color="0.65")
    ax.spines["top"].set_visible(False)
    if mode != "dual":
        ax.spines["right"].set_visible(False)


def plot_bar_panel(ax, counts, metrics, n_max=43):
    n_metrics = len(metrics)
    bar_w     = 0.88 / n_metrics
    x         = np.arange(len(TP_ORDER))
    offsets   = np.linspace(
        -(n_metrics - 1) / 2 * bar_w,
         (n_metrics - 1) / 2 * bar_w,
        n_metrics,
    )
    available      = counts["metric"].unique()
    legend_handles = []

    for metric, offset in zip(metrics, offsets):
        if metric not in available:
            continue
        color_base  = METRIC_COLOR_BASE.get(metric, "#999999")
        color_light = lighten(color_base)
        label       = METRIC_LABELS.get(metric, metric)
        sub = (counts[counts["metric"].eq(metric)]
               .set_index("tp").reindex(TP_ORDER).fillna(0))
        pos_vals   = sub["n_rois_pos"].values.astype(float)
        neg_vals   = sub["n_rois_neg"].values.astype(float)
        total_vals = sub["n_rois_total"].values.astype(float)
        xpos = x + offset
        ax.bar(xpos, pos_vals, bar_w,
               color=color_base, edgecolor="white", linewidth=0.5,
               alpha=0.92, zorder=3)
        ax.bar(xpos, neg_vals, bar_w, bottom=pos_vals,
               color=color_light, edgecolor="white", linewidth=0.5,
               alpha=0.92, zorder=3)
        for xi, tot in zip(xpos, total_vals):
            if tot > 0:
                ax.text(xi, tot + 0.4, str(int(tot)),
                        ha="center", va="bottom", fontsize=8, color="0.2")
        legend_handles.append((label, color_base, color_light))

    ax.axhline(n_max, color="0.45", linewidth=1.0, linestyle="--", zorder=2)
    ax.text(len(TP_ORDER) - 0.52, n_max + 0.4, f"n={n_max}",
            ha="right", va="bottom", fontsize=8, color="0.45")
    ax.set_xticks(x)
    ax.set_xticklabels([TP_LABELS[tp] for tp in TP_ORDER], fontsize=12)
    ax.set_xlim(-0.55, len(TP_ORDER) - 0.45)
    ax.set_ylim(0, n_max * 1.08)
    ax.set_ylabel("No. of ROIs with suprathreshold\neffects (|Cohen\u2019s $d$| > 0.20)",
                  fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, axis="y", alpha=0.22, linestyle=":", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend_elems = []
    for lbl, c_base, c_light in legend_handles:
        legend_elems.append(
            Patch(facecolor=c_base,  edgecolor="white", label=f"{lbl}: ctrl > mTBI")
        )
        legend_elems.append(
            Patch(facecolor=c_light, edgecolor="white", label=f"{lbl}: mTBI > ctrl")
        )
    ax.legend(handles=legend_elems, loc="upper left",
              bbox_to_anchor=(1.01, 0.9), borderaxespad=0,
              frameon=True, framealpha=0.9, edgecolor="0.8",
              fontsize=15, ncol=1)
    return legend_handles


# ===========================================================================
# Main
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--template-root",
                   default="/path/to/mTBI_Trondheim")
    p.add_argument("--tp",         default="00-admission")
    p.add_argument("--tp-label",   default="72 hours")
    p.add_argument("--thr",        type=float, default=0.20)
    p.add_argument("--out-suffix", default="_MRupdate")
    p.add_argument("--auto-paths", action="store_true")
    p.add_argument("--csv-fa",   default=None)
    p.add_argument("--csv-fwfa", default=None)
    p.add_argument("--csv-fd",   default=None)
    p.add_argument("--metric-fa",   default="FA")
    p.add_argument("--metric-fwfa", default="FA_fwe")
    p.add_argument("--metric-fd",   default="FD")
    p.add_argument("--xlim", nargs=2, type=float, default=[-0.4, 0.4])
    p.add_argument("--order-by", choices=["fa", "maxabs"], default="fa")
    p.add_argument("--outdir",   default=None)
    p.add_argument("--output-prefix", default="Figure2_group_effects")
    p.add_argument("--save-tiff",     action="store_true")
    p.add_argument("--show-intervals", action="store_true",
                   help="draw approximate element-wise intervals (off by default)")
    p.add_argument("--fixel-72h",  type=Path, default=None)
    p.add_argument("--fixel-3m",   type=Path, default=None)
    p.add_argument("--fixel-12m",  type=Path, default=None)
    p.add_argument("--panel-d-mode", default="pct",
                   choices=["bar", "line", "pct", "dual"])
    p.add_argument("--tiff-dpi",  type=int, default=600)
    p.add_argument("--png-dpi",   type=int, default=300)
    p.add_argument("--fig-width", type=float, default=7.5)
    p.add_argument("--fig-height",type=float, default=11.5)
    p.add_argument("--row-height",type=float, default=0.175)
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.template_root)

    def thr_tag(t): return f"{t:.2f}".replace(".", "p")
    base_tp = root / args.tp / "template_space" / "fod_template"
    tag = thr_tag(args.thr)

    if args.auto_paths:
        csv_fa   = str(base_tp / "JHU_space" / f"group_effect_summary_voxels_gt{tag}{args.out_suffix}.csv")
        csv_fwfa = str(base_tp / "JHU_space" / f"group_effect_summary_voxels_fwe_gt{tag}{args.out_suffix}.csv")
        csv_fd   = str(base_tp / "JHU_space" / f"group_effect_summary_fixels_gt{tag}_FD_FAreg{args.out_suffix}.csv")
    else:
        csv_fa   = args.csv_fa   or str(base_tp / "JHU_space" / VOXEL_FILE)
        csv_fwfa = args.csv_fwfa or str(base_tp / "JHU_space" / FWE_FILE)
        csv_fd   = args.csv_fd   or str(base_tp / "JHU_space" / FIXEL_FILE)

    outdir = Path(args.outdir) if args.outdir else base_tp / "JHU_space" / f"plots_group_effects{args.out_suffix}"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[info] forest CSV FA:   {csv_fa}")
    print(f"[info] forest CSV FWFA: {csv_fwfa}")
    print(f"[info] forest CSV FD:   {csv_fd}")

    # Load forest data
    df_fa   = load_metric_df(csv_fa,   args.metric_fa)
    df_fwfa = load_metric_df(csv_fwfa, args.metric_fwfa)
    df_fd   = load_metric_df(csv_fd,   args.metric_fd)

    df_fa, df_fwfa, df_fd = filter_by_threshold_union(df_fa, df_fwfa, df_fd, args.thr)
    roi_order = get_roi_order(df_fa, df_fwfa, df_fd)

    df_fa   = add_ci(align_to_order(df_fa,   roi_order))
    df_fwfa = add_ci(align_to_order(df_fwfa, roi_order))
    df_fd   = add_ci(align_to_order(df_fd,   roi_order))
    n_rois  = len(roi_order)
    print(f"[info] {n_rois} ROIs in forest plot")

    # Load bar chart data
    bar_data   = load_bar_all(root, args)
    bar_counts = compute_bar_counts(bar_data)
    all_bar_metrics = [m for m in (ANISOTROPY_METRICS + DIFFUSIVITY_METRICS)
                       if m in bar_counts["metric"].unique()]

    # Publication-width layout: 7.5 inches = 19.05 cm at native size.
    # Taller rather than wider: allows the ROI names to remain readable.
    top_h = max(7.3, args.row_height * n_rois)
    bot_h = 2.1
    fig_h = max(args.fig_height, top_h + bot_h + 1.7)
    fig_w = args.fig_width

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    outer_gs = GridSpec(
        2, 1, figure=fig,
        height_ratios=[top_h, bot_h],
        hspace=0.35,
        top=0.965, bottom=0.15,
        left=0.385, right=0.975,
    )

    top_gs = GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer_gs[0],
        wspace=0.18,
    )
    ax_fa = fig.add_subplot(top_gs[0, 0])
    ax_fwfa = fig.add_subplot(top_gs[0, 1], sharey=ax_fa)
    ax_fd = fig.add_subplot(top_gs[0, 2], sharey=ax_fa)

    # Panel D spans the ENTIRE width of panels A-C, with no side gaps.
    ax_d = fig.add_subplot(outer_gs[1])

    # Plot top row
    y_font        = 8.5  # Actual points at 19-cm native figure width.
    x_tick_font   = 9
    subtitle_font = 11

    plot_forest_panel(ax_fa,   df_fa,   "FA",    tuple(args.xlim),
                      "(A)", show_ylabels=True,
                      y_font=y_font, x_tick_font=x_tick_font,
                      subtitle_font=subtitle_font,
                      show_intervals=args.show_intervals)
    plot_forest_panel(ax_fwfa, df_fwfa, "FW-FA", tuple(args.xlim),
                      "(B)", show_ylabels=False,
                      y_font=y_font, x_tick_font=x_tick_font,
                      subtitle_font=subtitle_font,
                      show_intervals=args.show_intervals)
    plot_forest_panel(ax_fd,   df_fd,   "FD",    tuple(args.xlim),
                      "(C)", show_ylabels=False,
                      y_font=y_font, x_tick_font=x_tick_font,
                      subtitle_font=subtitle_font,
                      show_intervals=args.show_intervals)

    # Shared label immediately below A-C.
    fig.text(
        0.68,
        outer_gs[0].get_position(fig).y0 - 0.035,
        "Cohen\u2019s $d$ (Controls \u2212 mTBI)",
        ha="center", va="top", fontsize=10, fontweight="bold",
    )

    # Forest legend — fixed figure coordinates
    forest_legend = [
        Patch(facecolor=COLOUR_CONTROLS_HIGHER, edgecolor="white",
              label="Controls > mTBI"),
        Patch(facecolor=COLOUR_MTBI_HIGHER, edgecolor="white",
              label="mTBI > Controls"),
        (Line2D([0], [0], color=COLOUR_CI, lw=1.5, marker="o",
                markerfacecolor="black", markersize=5,
                label="Estimate \u00b1 approx. interval")
         if args.show_intervals else
         Line2D([0], [0], linestyle="none", marker="o",
                markerfacecolor="black", markeredgecolor="black", markersize=5,
                label="ROI estimate")),
        Line2D([0], [0], color=COLOUR_THRESHOLD, lw=1.2, linestyle="--",
               label=r"$|d| = 0.20$"),
    ]
    # Compact forest legend at the bottom: avoids expanding the width.
    fig.legend(handles=forest_legend,
               loc="lower center", bbox_to_anchor=(0.56, 0.35),
               frameon=False, fontsize=8.5, ncol=4,
               columnspacing=1.2, handlelength=1.6)

    # Plot bottom row
    mean_d_data = compute_mean_abs_d(bar_data)

    # Panel D — % change from 72h
    plot_line_panel(ax_d, mean_d_data, all_bar_metrics,
                    mode="pct", annotate=False, show_legend=False)
    # Increase all Panel D lettering for readability at journal print width.
    ax_d.set_ylabel("Change relative to 72 h (%)", fontsize=10)
    ax_d.tick_params(axis="both", labelsize=9.5)
    ax_d.set_title(
        "Relative temporal effect-size profile",
        loc="left", fontsize=11, y=1.04, pad=5, fontweight="bold",
    )
    ax_d.title.set_fontweight("bold")
    ax_d.text(-0.095, 1.04, "(D)", transform=ax_d.transAxes,
              ha="left", va="bottom", fontsize=11, fontweight="bold")

    # Panel D now carries its own metric key (previously shown in panel E).
    metric_markers = {"FA": "o", "FWFA": "s", "FD": "^", "MD": "D", "FWMD": "P"}
    handles_d = [
        Line2D([0], [0], color=METRIC_COLOR_BASE[m],
               marker=metric_markers[m],
               linestyle="-" if m in ANISOTROPY_METRICS else "--",
               linewidth=2.4, markersize=5.5, label=METRIC_LABELS[m])
        for m in all_bar_metrics
    ]
    ax_d.legend(handles=handles_d, loc="upper center",
                bbox_to_anchor=(0.5, -0.22), ncol=5,
                frameon=False, fontsize=9.5)

    # Save vector PDF alongside the existing PNG/TIFF outputs.
    pdf = outdir / f"{args.output_prefix}.pdf"
    fig.savefig(pdf, format="pdf", bbox_inches="tight", facecolor="white")
    print(f"[saved] PDF: {pdf}")

    # Save
    png = outdir / f"{args.output_prefix}.png"
    fig.savefig(png, dpi=args.png_dpi, bbox_inches="tight", facecolor="white")
    print(f"\n[saved] PNG: {png}")

    if args.save_tiff:
        tif = outdir / f"{args.output_prefix}.tiff"
        fig.savefig(tif, dpi=args.tiff_dpi, bbox_inches="tight",
                    facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
        print(f"[saved] TIFF: {tif}")

    plt.close(fig)
    print("[DONE]")


if __name__ == "__main__":
    main()