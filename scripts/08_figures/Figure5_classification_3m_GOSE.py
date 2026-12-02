#!/usr/bin/env python3
"""
Figure 5: Fully within-fold nested-CV classification of 3-month GOSE.

Inputs
------
gose3_ml_rederived_72h_3m_summary.csv
gose3_ml_rederived_72h_3m_fold_aucs.csv  (fold-level AUCs)

The script:
  * includes 72-hour and 3-month imaging only;
  * calculates paired fold-level delta-AUC contrasts with the Nadeau-Bengio
    corrected resampled t-test (variance x (1/J + n_test/n_train)), because
    repeated-CV folds share training participants;
  * applies BH-FDR across the four FD contrasts and, separately, all
    12 metric x contrast x time-point comparisons;
  * places stars for the primary FD family using q4 and for the
    secondary FA/FW-FA comparisons using q12;
  * audits the output against the final Table S11 values;
  * checks that the clinical-only model is identical across the FA, FW-FA
    and FD runs (panel A shows one clinical reference for all metrics);
  * draws panel A as points (mean +/- SD of outer-fold AUC), because the
    AUC axis does not start at zero; marker shape matches panel B.
FD is drawn at full opacity because it is the prespecified primary family
(q4); FA and FW-FA are secondary (q12) and drawn lighter.

Example
-------
python Figure5_ML_3m_GOSE_final.py \
  --save-tiff \
  --tiff-dpi 600 \
  --strict-final-values
"""

from pathlib import Path
import argparse
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import stats


ROOT = Path(
    "/path/to/"
    "mTBI_Trondheim"
)
NORM = ROOT / "normative_modelling_baseline_forward_crosssectional_MRupdate"
ML_DIR = NORM / "GCSfix" / "gose3_primary"  # GCS-harmonised rerun

DEFAULT_SUMMARY = ML_DIR / "gose3_ml_rederived_72h_3m_summary.csv"
DEFAULT_RESULTS = ML_DIR / "gose3_ml_rederived_72h_3m_fold_aucs.csv"
DEFAULT_OUTDIR = NORM / "figures" / "outcome_figure"
DEFAULT_CORRECTED = ML_DIR / "gose3_primary_corrected.csv"

COLORS = {
    "FA": "#0072B2",
    "FWFA": "#E69F00",
    "FD": "#009E73",
    "CLINICAL": "#999999",
    "CHANCE": "#CCCCCC",
}

METRICS = ["FA", "FWFA", "FD"]
MET_LABEL = {"FA": "FA", "FWFA": "FW-FA", "FD": "FD"}
TP_ORDER = ["00-admission", "03-months"]
TP_LABEL = {"00-admission": "72 hours", "03-months": "3 months\n(concurrent)"}

EXPECTED_DELTA = {
    ("00-admission", "FD", "METRIC_ONLY"): 0.064,
    ("00-admission", "FD", "CLIN_PLUS_METRIC"): 0.027,
    ("03-months", "FD", "METRIC_ONLY"): 0.078,
    ("03-months", "FD", "CLIN_PLUS_METRIC"): 0.067,
    ("00-admission", "FA", "METRIC_ONLY"): 0.104,
    ("00-admission", "FA", "CLIN_PLUS_METRIC"): 0.059,
    ("00-admission", "FWFA", "METRIC_ONLY"): 0.102,
    ("00-admission", "FWFA", "CLIN_PLUS_METRIC"): 0.068,
    ("03-months", "FA", "METRIC_ONLY"): 0.017,
    ("03-months", "FA", "CLIN_PLUS_METRIC"): -0.012,
    ("03-months", "FWFA", "METRIC_ONLY"): 0.049,
    ("03-months", "FWFA", "CLIN_PLUS_METRIC"): -0.004,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--output-prefix",
        default="Figure5_nestedCV_3m_GOSE",
    )
    parser.add_argument("--save-tiff", action="store_true")
    parser.add_argument("--tiff-dpi", type=int, default=600)
    parser.add_argument("--png-dpi", type=int, default=300)
    parser.add_argument("--fig-width", type=float, default=7.5)
    parser.add_argument("--fig-height", type=float, default=4.6)
    parser.add_argument("--corrected-csv", type=Path, default=DEFAULT_CORRECTED,
                        help="output of comment3_corrected_resampled_ttest.py, used as an audit")
    parser.add_argument("--strict-final-values", action="store_true")
    return parser.parse_args()


def normalise_metric(value):
    text = str(value).strip().upper().replace("-", "").replace("_", "")
    if text in {"FWFA", "FAFWE"}:
        return "FWFA"
    return text


def normalise_timepoint(value):
    text = str(value).strip().lower().replace("_", "-")
    aliases = {
        "00-admission": "00-admission", "72h": "00-admission",
        "72 h": "00-admission", "72 hours": "00-admission",
        "baseline": "00-admission",
        "03-months": "03-months", "3m": "03-months",
        "3 m": "03-months", "3 months": "03-months",
    }
    return aliases.get(text, text)


def normalise_feature_set(value):
    text = str(value).strip().upper().replace(" ", "_")
    aliases = {
        "CLINICAL": "CLINICAL",
        "FD_ONLY": "METRIC_ONLY",
        "METRIC_ONLY": "METRIC_ONLY",
        "CLIN_PLUS_FD": "CLIN_PLUS_METRIC",
        "CLINICAL_PLUS_FD": "CLIN_PLUS_METRIC",
        "CLIN_PLUS_METRIC": "CLIN_PLUS_METRIC",
        "CLINICAL_PLUS_METRIC": "CLIN_PLUS_METRIC",
    }
    return aliases.get(text, text)


def bh_fdr(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0, 1)
    out = np.empty_like(ranked)
    out[order] = ranked
    return out


def significance_stars(q):
    if not np.isfinite(q) or q >= 0.05:
        return ""
    if q < 0.001:
        return "★★★"
    if q < 0.01:
        return "★★"
    return "★"


def prepare_tables(summary, folds):
    summary = summary.copy()
    folds = folds.copy()

    for frame in (summary, folds):
        frame["metric_norm"] = frame["metric"].map(normalise_metric)
        frame["tp_norm"] = frame["timepoint"].map(normalise_timepoint)
        frame["fs_norm"] = frame["feature_set"].map(normalise_feature_set)

    summary = summary[
        summary["metric_norm"].isin(METRICS)
        & summary["tp_norm"].isin(TP_ORDER)
    ].copy()
    folds = folds[
        folds["metric_norm"].isin(METRICS)
        & folds["tp_norm"].isin(TP_ORDER)
    ].copy()

    required_folds = {"seed", "outer_fold", "test_auc"}
    missing = required_folds.difference(folds.columns)
    if missing:
        raise ValueError(f"Fold-level results are missing: {sorted(missing)}")

    return summary, folds


def check_clinical_reference(folds):
    """Panel A shows a single clinical reference. Confirm the clinical-only
    fold AUCs are the same in every metric's run before using one of them."""
    for tp in TP_ORDER:
        clinical = folds[
            (folds["tp_norm"] == tp) & (folds["fs_norm"] == "CLINICAL")
        ]
        wide = clinical.pivot_table(
            index=["seed", "outer_fold"], columns="metric_norm",
            values="test_auc", aggfunc="first",
        )
        missing = sorted(set(METRICS).difference(wide.columns))
        if missing:
            raise ValueError(f"{tp}: clinical rows missing for {missing}")
        spread = (wide[METRICS].max(axis=1) - wide[METRICS].min(axis=1)).max()
        if not np.isfinite(spread) or spread > 1e-9:
            raise ValueError(
                f"{TP_LABEL[tp]}: clinical-only fold AUCs differ across metric "
                f"runs (max difference {spread:.4g}). Panel A cannot use one "
                "clinical reference; show each metric's own clinical model."
            )
    print("[check] clinical-only model identical across FA, FW-FA and FD runs.")


def calculate_contrasts(folds):
    rows = []

    for tp in TP_ORDER:
        for metric in METRICS:
            base = folds[
                (folds["tp_norm"] == tp)
                & (folds["metric_norm"] == metric)
                & (folds["fs_norm"] == "CLINICAL")
            ][["seed", "outer_fold", "test_auc"]].rename(
                columns={"test_auc": "auc_ref"}
            )

            for alternative in ["METRIC_ONLY", "CLIN_PLUS_METRIC"]:
                alt = folds[
                    (folds["tp_norm"] == tp)
                    & (folds["metric_norm"] == metric)
                    & (folds["fs_norm"] == alternative)
                ][["seed", "outer_fold", "test_auc"]].rename(
                    columns={"test_auc": "auc_alt"}
                )

                sizes = folds[
                    (folds["tp_norm"] == tp)
                    & (folds["metric_norm"] == metric)
                    & (folds["fs_norm"] == "CLINICAL")
                ][["seed", "outer_fold", "n_train", "n_test"]]
                paired = base.merge(
                    alt, on=["seed", "outer_fold"], validate="one_to_one"
                ).merge(sizes, on=["seed", "outer_fold"], validate="one_to_one")
                if len(paired) != 25:
                    raise ValueError(
                        f"{tp} {metric} {alternative}: expected 25 paired "
                        f"outer folds, found {len(paired)}"
                    )

                delta = (
                    paired["auc_alt"].to_numpy(dtype=float)
                    - paired["auc_ref"].to_numpy(dtype=float)
                )
                # Nadeau-Bengio corrected resampled t-test.
                J = len(delta)
                ratio = float((paired["n_test"] / paired["n_train"]).mean())
                se = np.sqrt(delta.var(ddof=1) * (1.0 / J + ratio))
                t_stat = delta.mean() / se
                p = float(2 * stats.t.sf(abs(t_stat), J - 1))
                t_crit = stats.t.ppf(0.975, J - 1)
                ci_low = delta.mean() - t_crit * se
                ci_high = delta.mean() + t_crit * se

                rows.append({
                    "timepoint": tp,
                    "metric": metric,
                    "alternative": alternative,
                    "mean_delta_auc": float(delta.mean()),
                    "ci_low": float(ci_low),
                    "ci_high": float(ci_high),
                    "p": p,
                })

    contrasts = pd.DataFrame(rows)
    contrasts["q12"] = bh_fdr(contrasts["p"].to_numpy())

    contrasts["q4"] = np.nan
    fd_mask = contrasts["metric"].eq("FD")
    if fd_mask.sum() != 4:
        raise RuntimeError("The primary FD family must contain four tests.")
    contrasts.loc[fd_mask, "q4"] = bh_fdr(
        contrasts.loc[fd_mask, "p"].to_numpy()
    )
    return contrasts


def audit_final_values(contrasts, strict, tolerance=0.0006):
    mismatches = []
    for row in contrasts.itertuples(index=False):
        expected = EXPECTED_DELTA[(row.timepoint, row.metric, row.alternative)]
        if abs(row.mean_delta_auc - expected) > tolerance:
            mismatches.append(
                f"{TP_LABEL[row.timepoint]} {row.metric} {row.alternative}: "
                f"calculated {row.mean_delta_auc:+.3f}, expected {expected:+.3f}"
            )
    if mismatches:
        message = (
            "The supplied ML files do not reproduce the final Table S11 "
            "delta-AUC values:\n  - " + "\n  - ".join(mismatches)
        )
        if strict:
            raise ValueError(message)
        warnings.warn(message)
    else:
        print("[check] delta-AUC values agree with final Table S11.")


def audit_corrected(contrasts, path):
    """Check plotted CIs/p/q against the corrected-test CSV, if available."""
    if path is None or not Path(path).exists():
        warnings.warn(f"corrected-test CSV not found ({path}); audit skipped")
        return
    ref = pd.read_csv(path)
    ref["timepoint"] = ref["timepoint_code"].map(normalise_timepoint)
    ref["metric"] = ref["metric"].map(normalise_metric)
    m = contrasts.merge(ref, on=["timepoint", "metric", "alternative"], suffixes=("", "_ref"))
    if len(m) != len(contrasts):
        raise ValueError(f"audit matched {len(m)} of {len(contrasts)} contrasts")
    diffs = {
        "ci_low": (m["ci_low"] - m["ci_low_corrected"]).abs().max(),
        "ci_high": (m["ci_high"] - m["ci_high_corrected"]).abs().max(),
        "p": (m["p"] - m["p_corrected"]).abs().max(),
        "q12": (m["q12"] - m["q12_corrected"]).abs().max(),
    }
    if max(diffs.values()) > 1e-6:
        raise ValueError(f"plotted values differ from corrected CSV: {diffs}")
    print("[check] CIs, p and q12 agree with the corrected-test CSV.")


def get_summary_value(summary, tp, metric, feature_set, column):
    row = summary[
        (summary["tp_norm"] == tp)
        & (summary["metric_norm"] == metric)
        & (summary["fs_norm"] == feature_set)
    ]
    if row.empty:
        return np.nan
    return float(row.iloc[0][column])


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    for path, label in [
        (args.summary_csv, "summary"),
        (args.results_csv, "fold-level results"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} CSV not found: {path}")
        print(f"[info] {label}: {path}")

    summary, folds = prepare_tables(
        pd.read_csv(args.summary_csv),
        pd.read_csv(args.results_csv),
    )
    check_clinical_reference(folds)
    contrasts = calculate_contrasts(folds)
    audit_final_values(contrasts, args.strict_final_values)
    audit_corrected(contrasts, args.corrected_csv)
    n_sig = int(((contrasts["q4"] < 0.05) | (contrasts["q12"] < 0.05)).sum())
    print(f"[info] contrasts with q < 0.05: {n_sig} (stars are drawn only for these)")

    print("\n[delta-AUC contrasts]")
    print(contrasts.to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    contrast_csv = args.outdir / f"{args.output_prefix}_contrasts.csv"
    contrasts.to_csv(contrast_csv, index=False)

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(args.fig_width, args.fig_height))
    grid = GridSpec(
        1, 2, width_ratios=[1.30, 1.20], figure=fig,
        top=0.93, bottom=0.39, left=0.10, right=0.97, wspace=0.30,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])

    # Panel A: all final feature sets.
    # Points, not bars: the AUC axis does not start at zero. Marker shape
    # matches panel B (diamond = clinical, circle = metric only,
    # square = clinical + metric); FD at full opacity as the primary family.
    plot_specs = [
        ("FD", "CLINICAL", "Clinical", COLORS["CLINICAL"], "D", 1.0),
        ("FA", "METRIC_ONLY", "FA only", COLORS["FA"], "o", 0.55),
        ("FA", "CLIN_PLUS_METRIC", "Clinical + FA", COLORS["FA"], "s", 0.55),
        ("FWFA", "METRIC_ONLY", "FW-FA only", COLORS["FWFA"], "o", 0.55),
        ("FWFA", "CLIN_PLUS_METRIC", "Clinical + FW-FA", COLORS["FWFA"], "s", 0.55),
        ("FD", "METRIC_ONLY", "FD only", COLORS["FD"], "o", 1.0),
        ("FD", "CLIN_PLUS_METRIC", "Clinical + FD", COLORS["FD"], "s", 1.0),
    ]
    x = np.arange(len(TP_ORDER))
    width = 0.095
    offsets = (
        np.arange(len(plot_specs)) - (len(plot_specs) - 1) / 2
    ) * width
    a_tops = []
    a_bottoms = []

    for offset, (metric, feature_set, label, color, marker, alpha) in zip(
        offsets, plot_specs
    ):
        means = [
            get_summary_value(summary, tp, metric, feature_set, "mean_test_auc")
            for tp in TP_ORDER
        ]
        sds = [
            get_summary_value(summary, tp, metric, feature_set, "sd_test_auc")
            for tp in TP_ORDER
        ]
        ax_a.errorbar(
            x + offset, means, yerr=sds, fmt=marker, color=color,
            alpha=alpha, capsize=2.5, linewidth=1.3, markersize=5.5,
            label=label,
        )
        a_tops.extend(np.add(means, sds))
        a_bottoms.extend(np.subtract(means, sds))

        # Stars above all diffusion alternatives. FD uses q4 from the
        # prespecified four-test family; FA and FW-FA use q12 from the
        # secondary 12-contrast all-metric family.
        if feature_set != "CLINICAL":
            q_column = "q4" if metric == "FD" else "q12"
            for tp_index, tp in enumerate(TP_ORDER):
                q = float(contrasts.loc[
                    (contrasts["timepoint"] == tp)
                    & (contrasts["metric"] == metric)
                    & (contrasts["alternative"] == feature_set),
                    q_column,
                ].iloc[0])
                stars = significance_stars(q)
                if stars:
                    if feature_set == "METRIC_ONLY":
                        star_offset = {"FA": 0.010, "FWFA": 0.018, "FD": 0.026}[metric]
                    else:
                        star_offset = {"FA": 0.034, "FWFA": 0.042, "FD": 0.050}[metric]
                    ax_a.text(
                        x[tp_index] + offset,
                        means[tp_index] + sds[tp_index] + star_offset,
                        stars, ha="center", va="bottom",
                        fontsize=6.0, fontweight="bold",
                        clip_on=False, zorder=10,
                    )

    ax_a.axhline(0.5, color=COLORS["CHANCE"], linestyle=":", linewidth=1)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([TP_LABEL[tp] for tp in TP_ORDER])
    ax_a.set_ylabel("Outer-fold test AUC (mean ± SD)")
    ax_a.set_ylim(
        min(0.40, np.nanmin(a_bottoms) - 0.03),
        max(0.85, np.nanmax(a_tops) + 0.07),
    )
    ax_a.text(
        0.5, 0.5, "chance", transform=ax_a.get_yaxis_transform(),
        ha="center", va="bottom", fontsize=7, color="0.45",
    )
    ax_a.set_title("(A) Test AUC by feature set", loc="left", fontweight="bold")
    ax_a.grid(True, axis="y", alpha=0.22, linestyle=":")
    ax_a.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22),
        ncol=2, fontsize=7.5, columnspacing=0.8, frameon=False,
    )

    # Panel B: paired delta-AUC.
    star_texts_b = []  # Artist list for collision-free annotation placement.
    metric_offsets = {"FA": -0.16, "FWFA": 0.0, "FD": 0.16}
    contrast_offsets = {"METRIC_ONLY": -0.045, "CLIN_PLUS_METRIC": 0.045}
    markers = {"METRIC_ONLY": "o", "CLIN_PLUS_METRIC": "s"}

    for metric in METRICS:
        for alternative in ["METRIC_ONLY", "CLIN_PLUS_METRIC"]:
            sub = contrasts[
                (contrasts["metric"] == metric)
                & (contrasts["alternative"] == alternative)
            ].set_index("timepoint").reindex(TP_ORDER)

            xs = (
                np.arange(len(TP_ORDER))
                + metric_offsets[metric]
                + contrast_offsets[alternative]
            )
            means = sub["mean_delta_auc"].to_numpy(dtype=float)
            lower = means - sub["ci_low"].to_numpy(dtype=float)
            upper = sub["ci_high"].to_numpy(dtype=float) - means
            alpha = 1.0 if metric == "FD" else 0.55
            label = (
                f"{MET_LABEL[metric]} only"
                if alternative == "METRIC_ONLY"
                else f"Clinical + {MET_LABEL[metric]}"
            )
            ax_b.errorbar(
                xs, means, yerr=np.vstack([lower, upper]),
                fmt=markers[alternative], color=COLORS[metric],
                alpha=alpha, capsize=3, linewidth=1.5,
                markersize=6, label=label,
            )

            # FD stars use q4; secondary FA/FW-FA stars use q12.
            q_column = "q4" if metric == "FD" else "q12"
            q_values = sub[q_column].to_numpy(dtype=float)
            for x_value, mean, lower_error, upper_error, q in zip(
                xs, means, lower, upper, q_values
            ):
                stars = significance_stars(q)
                if not stars:
                    continue

                # Place clinical + FA and clinical + FW-FA annotations
                # below the lower confidence interval to avoid overlap.
                if metric in ("FA", "FWFA") and alternative == "CLIN_PLUS_METRIC":
                    star_y = mean - lower_error - 0.012
                    va = "top"
                else:
                    # All remaining annotations stay above the upper CI.
                    lift = {
                        ("FD", "METRIC_ONLY"): 0.012,
                        ("FD", "CLIN_PLUS_METRIC"): 0.010,
                        ("FA", "METRIC_ONLY"): 0.024,
                        ("FWFA", "METRIC_ONLY"): 0.034,
                    }[(metric, alternative)]
                    star_y = mean + upper_error + lift
                    va = "bottom"

                star_artist = ax_b.text(
                    x_value, star_y, stars,
                    ha="center", va=va,
                    fontsize=6.0, fontweight="bold",
                    clip_on=False, zorder=10,
                )
                star_texts_b.append(star_artist)

    ax_b.axhline(0, color="black", linewidth=0.8)
    ax_b.set_xticks(np.arange(len(TP_ORDER)))
    ax_b.set_xticklabels([TP_LABEL[tp] for tp in TP_ORDER])
    ax_b.set_ylabel("ΔAUC versus clinical model\n(corrected 95% CI)")
    ax_b.set_title("(B) Paired outer-fold ΔAUC", loc="left", fontweight="bold")
    ax_b.grid(True, axis="y", alpha=0.22, linestyle=":")
    ax_b.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22),
        ncol=2, fontsize=7.5, columnspacing=0.8, frameon=False,
    )

    # Additional headroom for the secondary significance annotations.
    y_min, y_max = ax_b.get_ylim()
    ax_b.set_ylim(min(y_min, -0.12), max(y_max, 0.36))

    # Resolve overlap between star strings in display coordinates. We move
    # annotations upward only (never change their significance or data points).
    # Doing this after the final axes limits gives stable positions in PDF/PNG/TIFF.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed_boxes = []
    from matplotlib.transforms import Bbox
    for star_artist in sorted(star_texts_b, key=lambda a: (a.get_position()[0], a.get_position()[1])):
        for _ in range(24):
            bbox = star_artist.get_window_extent(renderer).expanded(1.10, 1.12)
            if not any(bbox.overlaps(other) for other in placed_boxes):
                break
            x, y = star_artist.get_position()
            pixel_xy = ax_b.transData.transform((x, y))
            new_y = ax_b.transData.inverted().transform(
                (pixel_xy[0], pixel_xy[1] + 10)
            )[1]
            star_artist.set_y(new_y)
        placed_boxes.append(star_artist.get_window_extent(renderer).expanded(1.10, 1.12))

    # Vector PDF for journal submission (fonts preserved as TrueType).
    pdf = args.outdir / f"{args.output_prefix}.pdf"
    fig.savefig(pdf, format="pdf", bbox_inches="tight", facecolor="white")
    print(f"[saved] {pdf}")

    png = args.outdir / f"{args.output_prefix}.png"
    fig.savefig(png, dpi=args.png_dpi, bbox_inches="tight", facecolor="white")
    print(f"[saved] {png}")

    if args.save_tiff:
        tiff = args.outdir / f"{args.output_prefix}.tiff"
        fig.savefig(
            tiff, dpi=args.tiff_dpi, bbox_inches="tight", facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        print(f"[saved] {tiff}")

    plt.close(fig)
    print("[done]")


if __name__ == "__main__":
    main()