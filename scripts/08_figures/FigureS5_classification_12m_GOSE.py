#!/usr/bin/env python3
"""
Figure S5: fully within-fold nested-CV classification of
12-month GOSE.

This is intentionally separate from the 3-month-outcome figure because:
  * the outcome is 12-month GOSE;
  * the available final analysis uses 72-hour and 3-month imaging only;
  * both imaging time points are prospective;
  * Panel B uses the Nadeau-Bengio corrected resampled t-test results
    (comment3_corrected_resampled_ttest.py output), because repeated-CV
    folds share training participants.

Checks and styling (matched to Figure 5):
  * panel A is drawn as points (mean +/- SD of outer-fold AUC), because the
    AUC axis does not start at zero; marker shape matches panel B
    (diamond = clinical, circle = metric only, square = clinical + metric);
  * the clinical-only summary must be identical across the FA, FW-FA and FD
    runs, because panel A shows one clinical reference;
  * every panel-B mean delta-AUC must equal the panel-A mean difference
    (model minus clinical), so the two panels cannot drift apart;
  * FD is drawn at full opacity as the prespecified primary family (q4);
    FA and FW-FA are secondary (q12) and drawn lighter.

Inputs
------
gose12_ml_rederived_summary.csv
gose12_ml_corrected_resampled_ttest.csv   (--results-csv)

python /path/to/mTBI_Trondheim/scripts/plots/composite_scores/Figure_S5_ML_12m_GOSE_publication.py \
  --summary-csv /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/GCSfix/gose12_primary/gose12_ml_rederived_72h_3m_summary.csv \
  --results-csv /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/GCSfix/gose12_primary/gose12_primary_corrected.csv \
  --outdir /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/figures/outcome_figure \
  --output-prefix FigureS_ML_12m_GOSE \
  --composite-mode within_fold_rederived_72h_3m \
  --png-dpi 300 \
  --save-tiff \
  --tiff-dpi 600
"""

from pathlib import Path
import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec


ROOT = Path(
    "/path/to/"
    "mTBI_Trondheim"
)
NORM = ROOT / "normative_modelling_baseline_forward_crosssectional_MRupdate"
ML_DIR = NORM / "GCSfix" / "gose12_primary"  # GCS-harmonised rerun

DEFAULT_SUMMARY = ML_DIR / "gose12_ml_rederived_72h_3m_summary.csv"
DEFAULT_RESULTS = ML_DIR / "gose12_primary_corrected.csv"
DEFAULT_OUTDIR = NORM / "figures" / "outcome_figure"

MODE = "within_fold_rederived_72h_3m"
TP_ORDER = ["00-admission", "03-months"]
TP_LABEL = {
    "00-admission": "72 hours",
    "03-months": "3 months",
}
METRICS = ["FA", "FWFA", "FD"]
MET_LABEL = {"FD": "FD", "FA": "FA", "FWFA": "FW-FA"}
COLORS = {
    "FD": "#009E73",
    "FA": "#0072B2",
    "FWFA": "#E69F00",
    "CLINICAL": "#999999",
    #"CHANCE": "#CCCCCC",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--output-prefix",
        default="Figure_S5_ML_12m_GOSE",
    )
    parser.add_argument("--composite-mode", default=MODE)
    parser.add_argument("--save-tiff", action="store_true")
    parser.add_argument("--tiff-dpi", type=int, default=600)
    parser.add_argument("--png-dpi", type=int, default=300)
    parser.add_argument("--fig-width", type=float, default=7.5)
    parser.add_argument("--fig-height", type=float, default=4.2)
    return parser.parse_args()


def stars(q):
    if not np.isfinite(q) or q >= 0.05:
        return ""
    if q < 0.001:
        return "★★★"
    if q < 0.01:
        return "★★"
    return "★"


def require_columns(df, columns, label):
    missing = set(columns).difference(df.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    for path, label in [
        (args.summary_csv, "12-month ML summary"),
        (args.results_csv, "12-month ML contrasts"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
        print(f"[info] {label}: {path}")

    summary = pd.read_csv(args.summary_csv)
    results = pd.read_csv(args.results_csv)

    require_columns(
        summary,
        [
            "composite_mode", "timepoint_code", "metric", "feature_set",
            "mean_test_auc", "sd_test_auc",
        ],
        "summary CSV",
    )
    require_columns(
        results,
        [
            "timepoint_code", "metric", "contrast", "mean_delta_auc",
            "ci_low_corrected", "ci_high_corrected", "p_corrected",
            "q4_corrected", "q12_corrected",
        ],
        "corrected results CSV",
    )

    summary = summary[
        summary["composite_mode"].eq(args.composite_mode)
    ].copy()
    results = results[results["timepoint_code"].isin(TP_ORDER)].copy()
    if len(results) != 12:
        raise ValueError(f"expected 12 prospective contrasts, found {len(results)}")

    if summary.empty or results.empty:
        raise ValueError(
            f"No rows found for composite_mode={args.composite_mode!r}."
        )

    if results.duplicated(["timepoint_code", "metric", "contrast"]).any():
        raise ValueError("Duplicate timepoint/metric/contrast rows in the corrected results CSV.")

    # Panel A shows a single clinical reference: confirm it is the same in
    # every metric's run.
    for tp in TP_ORDER:
        clinical = summary[
            (summary["timepoint_code"] == tp)
            & (summary["feature_set"] == "CLINICAL")
            & (summary["metric"].isin(METRICS))
        ]
        if sorted(clinical["metric"]) != sorted(METRICS):
            raise ValueError(f"{tp}: clinical rows missing for some metrics:\n{clinical}")
        for column in ["mean_test_auc", "sd_test_auc"]:
            spread = clinical[column].max() - clinical[column].min()
            if spread > 1e-9:
                raise ValueError(
                    f"{TP_LABEL[tp]}: clinical-only {column} differs across metric "
                    f"runs (range {spread:.4g}); panel A cannot use one clinical reference."
                )
    print("[check] clinical-only model identical across FA, FW-FA and FD runs.")

    # Panel B delta must equal the panel A difference in means.
    for tp in TP_ORDER:
        clinical_mean = float(summary.loc[
            (summary["timepoint_code"] == tp)
            & (summary["feature_set"] == "CLINICAL")
            & (summary["metric"] == "FD"),
            "mean_test_auc",
        ].iloc[0])
        for metric in METRICS:
            for feature_set, contrast in [
                ("METRIC_ONLY", f"{MET_LABEL[metric]}-only vs Clinical"),
                ("CLIN_PLUS_METRIC", f"Clinical+{MET_LABEL[metric]} vs Clinical"),
            ]:
                model_mean = summary.loc[
                    (summary["timepoint_code"] == tp)
                    & (summary["metric"] == metric)
                    & (summary["feature_set"] == feature_set),
                    "mean_test_auc",
                ]
                delta = results.loc[
                    (results["timepoint_code"] == tp)
                    & (results["metric"] == metric)
                    & (results["contrast"] == contrast),
                    "mean_delta_auc",
                ]
                if len(model_mean) != 1 or len(delta) != 1:
                    raise ValueError(f"Missing row for {tp} {metric} {feature_set}")
                expected = float(model_mean.iloc[0]) - clinical_mean
                if abs(float(delta.iloc[0]) - expected) > 1e-6:
                    raise ValueError(
                        f"{TP_LABEL[tp]} {contrast}: panel B delta {float(delta.iloc[0]):+.4f} "
                        f"differs from panel A difference {expected:+.4f}; check that the "
                        "summary and corrected-results files come from the same run."
                    )
    print("[check] panel B delta-AUC equals panel A mean differences.")

    print("\n[prospective contrasts]")
    display = [
        "timepoint", "note", "metric", "contrast",
        "mean_delta_auc", "ci_low_corrected", "ci_high_corrected",
        "p_corrected", "q4_corrected", "q12_corrected",
    ]
    print(results[[c for c in display if c in results.columns]].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(args.fig_width, args.fig_height))
    #fig.suptitle(
    #    "Nested cross-validated discrimination of 12-month GOSE",
    #    fontsize=15, fontweight="bold",
    #)
    grid = GridSpec(
        1, 2, width_ratios=[1.45, 1.0], figure=fig,
        top=0.92, bottom=0.34, left=0.10, right=0.98, wspace=0.42,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])

    x = np.arange(len(TP_ORDER))
    # Points, not bars: the AUC axis does not start at zero.
    plot_specs = [
        ("FD", "CLINICAL", "Clinical", COLORS["CLINICAL"], "D", 1.0),
        ("FA", "METRIC_ONLY", "FA only", COLORS["FA"], "o", 0.55),
        ("FA", "CLIN_PLUS_METRIC", "Clinical + FA", COLORS["FA"], "s", 0.55),
        ("FWFA", "METRIC_ONLY", "FW-FA only", COLORS["FWFA"], "o", 0.55),
        ("FWFA", "CLIN_PLUS_METRIC", "Clinical + FW-FA", COLORS["FWFA"], "s", 0.55),
        ("FD", "METRIC_ONLY", "FD only", COLORS["FD"], "o", 1.0),
        ("FD", "CLIN_PLUS_METRIC", "Clinical + FD", COLORS["FD"], "s", 1.0),
    ]
    a_tops = []
    a_bottoms = []
    width = 0.095
    offsets = (
        np.arange(len(plot_specs)) - (len(plot_specs) - 1) / 2
    ) * width

    for offset, (metric, feature_set, label, color, marker, alpha) in zip(
        offsets, plot_specs
    ):
        sub = summary[
            (summary["metric"] == metric)
            & (summary["feature_set"] == feature_set)
        ].set_index("timepoint_code").reindex(TP_ORDER)

        means_a = sub["mean_test_auc"].to_numpy(dtype=float)
        sds_a = sub["sd_test_auc"].to_numpy(dtype=float)
        ax_a.errorbar(
            x + offset, means_a, yerr=sds_a, fmt=marker, color=color,
            alpha=alpha, capsize=2.5, linewidth=1.3, markersize=5.5,
            label=label,
        )
        a_tops.extend(means_a + sds_a)
        a_bottoms.extend(means_a - sds_a)

        # Significance versus clinical-only: FD uses the prespecified primary
        # four-test family; FA and FW-FA use the all-metric 12-test family.
        # The clinical-only bar is a reference and never receives a star.
        if feature_set != "CLINICAL":
            metric_label = MET_LABEL[metric]
            contrast_text = (
                f"{metric_label}-only vs Clinical"
                if feature_set == "METRIC_ONLY"
                else f"Clinical+{metric_label} vs Clinical"
            )
            q_column = "q4_corrected" if metric == "FD" else "q12_corrected"
            for tp_index, tp in enumerate(TP_ORDER):
                row = results[
                    (results["timepoint_code"] == tp)
                    & (results["metric"] == metric)
                    & (results["contrast"] == contrast_text)
                ]
                if len(row) != 1:
                    raise ValueError(
                        f"Expected exactly one significance result for "
                        f"{metric} / {tp} / {contrast_text}; found {len(row)}"
                    )
                q = float(row.iloc[0][q_column])
                mark = stars(q)
                if mark:
                    sd = float(sub.loc[tp, "sd_test_auc"])
                    ax_a.text(
                        x[tp_index] + offset,
                        means_a[tp_index] + sd + 0.012,
                        mark, ha="center", va="bottom",
                        fontsize=8, fontweight="bold",
                    )

    ax_a.axhline(0.5, color=COLORS["CHANCE"], linestyle=":", linewidth=1)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([TP_LABEL[tp] for tp in TP_ORDER])
    ax_a.tick_params(axis="x", labelsize=8)
    ax_a.set_ylabel("Outer-fold test AUC (mean ± SD)")
    ax_a.set_ylim(
        min(0.35, np.nanmin(a_bottoms) - 0.03),
        max(0.85, np.nanmax(a_tops) + 0.07),
    )
    ax_a.text(
        0.5, 0.5, "chance", transform=ax_a.get_yaxis_transform(),
        ha="center", va="bottom", fontsize=7, color="0.45",
    )
    ax_a.set_title("(A) Test AUC by feature set", loc="left", fontweight="bold")
    ax_a.grid(True, axis="y", alpha=0.22, linestyle=":")
    ax_a.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.24),
        ncol=2, frameon=False, fontsize=6.8, columnspacing=0.7,
        handlelength=1.5, handletextpad=0.35, labelspacing=0.4,
    )

    metric_offsets = {"FA": -0.16, "FWFA": 0.0, "FD": 0.16}
    contrast_offsets = {
        "METRIC_ONLY": -0.045,
        "CLIN_PLUS_METRIC": 0.045,
    }
    markers = {"METRIC_ONLY": "o", "CLIN_PLUS_METRIC": "s"}

    for metric in METRICS:
        for feature_set in ["METRIC_ONLY", "CLIN_PLUS_METRIC"]:
            expected_contrast = (
                f"{MET_LABEL[metric]}-only vs Clinical"
                if feature_set == "METRIC_ONLY"
                else f"Clinical+{MET_LABEL[metric]} vs Clinical"
            )
            sub = results[
                (results["metric"] == metric)
                & (results["contrast"] == expected_contrast)
            ].set_index("timepoint_code").reindex(TP_ORDER)

            xs = (
                x + metric_offsets[metric] + contrast_offsets[feature_set]
            )
            means = sub["mean_delta_auc"].to_numpy(dtype=float)
            lower = means - sub["ci_low_corrected"].to_numpy(dtype=float)
            upper = sub["ci_high_corrected"].to_numpy(dtype=float) - means
            alpha = 1.0 if metric == "FD" else 0.55
            label = (
                f"{MET_LABEL[metric]} only"
                if feature_set == "METRIC_ONLY"
                else f"Clinical + {MET_LABEL[metric]}"
            )
            ax_b.errorbar(
                xs, means, yerr=np.vstack([lower, upper]),
                fmt=markers[feature_set], color=COLORS[metric],
                alpha=alpha, capsize=3, linewidth=1.5,
                markersize=6, label=label,
            )

            # FD uses q4 (primary family); FA/FW-FA use q12, as in panel A.
            q_col_b = "q4_corrected" if metric == "FD" else "q12_corrected"
            for i, (x_value, mean, upper_error) in enumerate(
                zip(xs, means, upper)
            ):
                q = float(sub.iloc[i][q_col_b])
                mark = stars(q)
                if mark:
                    star_offset = 0.012

                    # Lower only the 72-hour FA-only significance marker.
                    if (
                        metric == "FA"
                        and feature_set == "METRIC_ONLY"
                        and TP_ORDER[i] == "00-admission"
                    ):
                        star_offset = 0.002

                    ax_b.text(
                        x_value,
                        mean + upper_error + star_offset,
                        mark,
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        fontweight="bold",
                    )

    # Extra horizontal padding keeps the leftmost 72-hour significance stars off the axis.
    ax_b.set_xlim(-0.38, 1.32)
    ax_b.axhline(0, color="black", linewidth=0.8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([TP_LABEL[tp] for tp in TP_ORDER])
    ax_b.tick_params(axis="x", labelsize=8)
    ax_b.set_ylabel("ΔAUC versus clinical model\n(corrected 95% CI)")
    ax_b.set_title("(B) Paired outer-fold ΔAUC", loc="left", fontweight="bold")
    ax_b.grid(True, axis="y", alpha=0.22, linestyle=":")
    ax_b.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.24),
        ncol=2, frameon=False, fontsize=6.8, columnspacing=0.7,
        handlelength=1.5, handletextpad=0.35, labelspacing=0.4,
    )
    png = args.outdir / f"{args.output_prefix}.png"
    fig.savefig(png, dpi=args.png_dpi, facecolor="white")
    pdf = args.outdir / f"{args.output_prefix}.pdf"
    fig.savefig(pdf, facecolor="white")
    print(f"[saved] {pdf}")
    print(f"[saved] {png}")

    if args.save_tiff:
        tiff = args.outdir / f"{args.output_prefix}.tiff"
        # Write a true RGB TIFF (rather than a palette or RGBA image).
        from PIL import Image
        import io
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=args.tiff_dpi, facecolor="white")
        buffer.seek(0)
        with Image.open(buffer) as im:
            im.convert("RGB").save(tiff, format="TIFF", compression="tiff_lzw")
        print(f"[saved] {tiff}")

    plt.close(fig)
    print("[done]")


if __name__ == "__main__":
    main()
