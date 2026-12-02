#!/usr/bin/env python3
"""
Exploratory improvement association analysis.

Restricted to participants with GOSE <=7 at 3 months and observed
12-month GOSE. Tests whether fixed, previously defined direction-aligned
diffusion composites at 72 hours or 3 months are associated with
subsequent improvement to GOSE 8 by 12 months.

Outcome groups
--------------
stable poor:
    GOSE <=7 at both 3 and 12 months

improved:
    GOSE <=7 at 3 months and GOSE 8 at 12 months

Direction convention
--------------------
Cliff's delta is defined as stable poor minus improved.
Stable poor is the positive ROC class.

Therefore:
    positive delta and AUC >0.5 indicate higher mTBI-aligned composite
    scores among participants who remained incompletely recovered.

Analyses
--------
Mann-Whitney U, Cliff's delta, and raw-score AUC for:
    3 metrics x 2 imaging timepoints = 6 planned tests.

BH-FDR is applied across this fixed six-test family. Planned rows are
retained even when a cell is not estimable.

No nested-CV models are included because the restricted groups are small
and the model-based estimates were unstable and uniformly null.

Outputs
-------
gose12_improvement_results.csv
gose12_improvement_figure.png
gose12_improvement_figure.tiff  (with --save-tiff)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


METRIC_ORDER = ["FD", "FA", "FWFA"]
METRIC_LABEL = {"FD": "FD", "FA": "FA", "FWFA": "FW-FA"}
METRIC_COLOR = {"FD": "#009E73", "FA": "#0072B2", "FWFA": "#E69F00"}

TP_ORDER = ["00-admission", "03-months"]
TP_LABEL = {"00-admission": "72 h", "03-months": "3 m"}
PLANNED_FAMILY_SIZE = len(METRIC_ORDER) * len(TP_ORDER)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-csv", type=Path, required=True)
    parser.add_argument("--dm-72h", type=Path, required=True)
    parser.add_argument("--dm-3m", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("."))
    parser.add_argument("--save-tiff", action="store_true")
    parser.add_argument("--tiff-dpi", type=int, default=600)
    return parser.parse_args()


def normalise_subject_id(series):
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def require_columns(dataframe, required, source):
    missing = sorted(set(required).difference(dataframe.columns))
    if missing:
        raise KeyError(f"{source} is missing required columns: {missing}")


def validate_binary(dataframe, column, label):
    dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")
    invalid = sorted(
        set(dataframe.loc[dataframe[column].notna(), column].unique())
        - {0, 1}
    )
    if invalid:
        raise ValueError(
            f"{label} must contain only 0, 1, or missing; found {invalid}."
        )


def load_composites(path):
    scores = pd.read_csv(path)
    require_columns(
        scores,
        [
            "subject_id",
            "roi_set",
            "timepoint",
            "metric",
            "weighted_mean_aligned_z",
        ],
        str(path),
    )
    scores = scores.loc[
        scores["roi_set"].eq("allROI_per_metric")
        & scores["timepoint"].isin(TP_ORDER)
        & scores["metric"].isin(METRIC_ORDER),
        [
            "subject_id",
            "timepoint",
            "metric",
            "weighted_mean_aligned_z",
        ],
    ].copy()
    scores.rename(
        columns={"weighted_mean_aligned_z": "composite"},
        inplace=True,
    )
    scores["subject_id"] = normalise_subject_id(scores["subject_id"])
    scores["composite"] = pd.to_numeric(
        scores["composite"], errors="coerce"
    )
    scores = scores.dropna(subset=["subject_id"])

    duplicated = scores.duplicated(
        ["subject_id", "timepoint", "metric"], keep=False
    )
    if duplicated.any():
        examples = (
            scores.loc[
                duplicated,
                ["subject_id", "timepoint", "metric"],
            ]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            "Composite rows are not unique by subject x timepoint x "
            f"metric. Examples: {examples}"
        )
    return scores


def load_poor_3m_cohort(path, label):
    design = pd.read_csv(path)
    require_columns(
        design,
        [
            "groups",
            "subject_id",
            "GOSE_bin",
            "GOSE_12m_bin",
        ],
        f"{label} design matrix ({path})",
    )

    design = design.loc[design["groups"].eq(-1)].copy()
    design["subject_id"] = normalise_subject_id(design["subject_id"])
    validate_binary(design, "GOSE_bin", f"{label} GOSE_bin")
    validate_binary(
        design,
        "GOSE_12m_bin",
        f"{label} GOSE_12m_bin",
    )

    if "GOSE_3months" in design.columns:
        raw = pd.to_numeric(design["GOSE_3months"], errors="coerce")
        observed = raw.notna() & design["GOSE_bin"].notna()
        expected = np.where(raw.eq(8), 1.0, 0.0)
        mismatch = observed & ~np.isclose(
            design["GOSE_bin"], expected, equal_nan=True
        )
        if mismatch.any():
            examples = design.loc[
                mismatch,
                ["subject_id", "GOSE_3months", "GOSE_bin"],
            ].head(10)
            raise ValueError(
                f"{label}: inconsistent 3-month GOSE coding. Examples:\n"
                f"{examples.to_string(index=False)}"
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
        examples = (
            design.loc[duplicated, "subject_id"].head(10).tolist()
        )
        raise ValueError(
            f"{label}: duplicate mTBI subject rows found. "
            f"Examples: {examples}"
        )

    cohort = design.loc[
        design["GOSE_bin"].eq(0)
        & design["GOSE_12m_bin"].notna(),
        ["subject_id", "GOSE_12m_bin"],
    ].copy()
    cohort.rename(columns={"GOSE_12m_bin": "improved"}, inplace=True)
    cohort["improved"] = cohort["improved"].astype(int)
    return cohort


def validate_cross_matrix_outcomes(cohort_72h, cohort_3m):
    shared = cohort_72h.merge(
        cohort_3m,
        on="subject_id",
        how="inner",
        suffixes=("_72h", "_3m"),
        validate="one_to_one",
    )
    mismatch = shared["improved_72h"] != shared["improved_3m"]
    if mismatch.any():
        raise ValueError(
            "Improvement outcome disagrees between design matrices for: "
            f"{shared.loc[mismatch, 'subject_id'].head(10).tolist()}"
        )


def apply_bh_planned_family(p_values, family_size):
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan, dtype=float)
    valid = np.isfinite(p_values)
    if not valid.any():
        return adjusted

    values = p_values[valid]
    order = np.argsort(values)
    ranked = (
        values[order]
        * family_size
        / np.arange(1, len(values) + 1)
    )
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)

    restored = np.empty_like(ranked)
    restored[order] = ranked
    adjusted[valid] = restored
    return adjusted


def analyse_cell(cohort, composites, timepoint, metric):
    comp = composites.loc[
        composites["timepoint"].eq(timepoint)
        & composites["metric"].eq(metric),
        ["subject_id", "composite"],
    ]
    merged = cohort.merge(
        comp,
        on="subject_id",
        how="inner",
        validate="one_to_one",
    ).dropna(subset=["improved", "composite"])

    stable = merged.loc[
        merged["improved"].eq(0),
        "composite",
    ].to_numpy(dtype=float)
    improved = merged.loc[
        merged["improved"].eq(1),
        "composite",
    ].to_numpy(dtype=float)

    row = {
        "timepoint_code": timepoint,
        "timepoint": TP_LABEL[timepoint],
        "metric": metric,
        "n_total": len(merged),
        "n_stable_poor": len(stable),
        "n_improved": len(improved),
        "mannwhitney_U_stable_poor": np.nan,
        "cliffs_delta_stable_poor_minus_improved": np.nan,
        "auc_stable_poor_positive": np.nan,
        "p_mw": np.nan,
        "estimable": False,
    }

    if len(stable) >= 3 and len(improved) >= 3:
        u_stable, p_value = stats.mannwhitneyu(
            stable,
            improved,
            alternative="two-sided",
            method="auto",
        )
        auc = u_stable / (len(stable) * len(improved))
        delta = 2.0 * auc - 1.0
        row.update(
            {
                "mannwhitney_U_stable_poor": float(u_stable),
                "cliffs_delta_stable_poor_minus_improved": float(delta),
                "auc_stable_poor_positive": float(auc),
                "p_mw": float(p_value),
                "estimable": True,
            }
        )
    return row


def plot_results(results, outdir, save_tiff, tiff_dpi):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(TP_ORDER))
    width = 0.22
    offsets = [-width, 0.0, width]

    for metric, offset in zip(METRIC_ORDER, offsets):
        subset = (
            results.loc[results["metric"].eq(metric)]
            .set_index("timepoint_code")
            .reindex(TP_ORDER)
        )
        values = subset[
            "cliffs_delta_stable_poor_minus_improved"
        ].to_numpy(dtype=float)
        significant = (
            subset["fdr_sig_6test"].fillna(False).to_numpy(dtype=bool)
        )

        axis.bar(
            x + offset,
            values,
            width * 0.88,
            color=METRIC_COLOR[metric],
            alpha=0.85,
            label=METRIC_LABEL[metric],
            edgecolor="white",
            linewidth=0.5,
        )

        for x_value, value, is_significant in zip(
            x + offset,
            values,
            significant,
        ):
            if not is_significant or not np.isfinite(value):
                continue
            vertical_alignment = "bottom" if value >= 0 else "top"
            y_value = value + 0.025 if value >= 0 else value - 0.025
            axis.text(
                x_value,
                y_value,
                "\u2605",
                ha="center",
                va=vertical_alignment,
                fontweight="bold",
            )

    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels([TP_LABEL[tp] for tp in TP_ORDER])
    axis.set_ylim(-1.0, 1.0)
    axis.set_ylabel(
        "Cliff's delta (stable poor minus improved)"
    )
    axis.set_title(
        "Exploratory diffusion associations with subsequent improvement\n"
        "among participants with GOSE <=7 at 3 months",
        fontweight="bold",
    )
    axis.legend(frameon=False)
    axis.grid(True, axis="y", alpha=0.2, linestyle=":")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()

    png_path = outdir / "gose12_improvement_figure.png"
    fig.savefig(
        png_path,
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
    )
    print(f"[saved] {png_path}")

    if save_tiff:
        tiff_path = outdir / "gose12_improvement_figure.tiff"
        fig.savefig(
            tiff_path,
            dpi=tiff_dpi,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        print(f"[saved] {tiff_path}")

    plt.close(fig)


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print("[info] Restricted to GOSE<=7 at 3 months")
    print("[info] Stable poor is the positive group for delta and AUC")

    composites = load_composites(args.scores_csv)
    cohort_72h = load_poor_3m_cohort(args.dm_72h, "72 h")
    cohort_3m = load_poor_3m_cohort(args.dm_3m, "3 m")
    validate_cross_matrix_outcomes(cohort_72h, cohort_3m)

    cohort_map = {
        "00-admission": cohort_72h,
        "03-months": cohort_3m,
    }

    for timepoint in TP_ORDER:
        cohort = cohort_map[timepoint]
        print(
            f"[info] {TP_LABEL[timepoint]} eligible cohort: "
            f"n={len(cohort)}, "
            f"stable_poor={int((cohort['improved'] == 0).sum())}, "
            f"improved={int((cohort['improved'] == 1).sum())}"
        )

    rows = []
    for timepoint in TP_ORDER:
        for metric in METRIC_ORDER:
            row = analyse_cell(
                cohort=cohort_map[timepoint],
                composites=composites,
                timepoint=timepoint,
                metric=metric,
            )
            rows.append(row)
            print(
                f"[info] {TP_LABEL[timepoint]} {metric}: "
                f"stable={row['n_stable_poor']}, "
                f"improved={row['n_improved']}, "
                f"delta={row['cliffs_delta_stable_poor_minus_improved']}, "
                f"p={row['p_mw']}"
            )

    results = pd.DataFrame(rows)
    if len(results) != PLANNED_FAMILY_SIZE:
        raise RuntimeError(
            f"Expected {PLANNED_FAMILY_SIZE} planned rows; "
            f"obtained {len(results)}."
        )

    results["q_bh_mw_6test"] = apply_bh_planned_family(
        results["p_mw"],
        family_size=PLANNED_FAMILY_SIZE,
    )
    results["fdr_sig_6test"] = (
        results["q_bh_mw_6test"].lt(0.05)
    )

    result_path = args.outdir / "gose12_improvement_results.csv"
    results.to_csv(result_path, index=False)
    print(f"[saved] {result_path}")

    print("\n=== IMPROVEMENT ASSOCIATIONS ===")
    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.6g}",
        )
    )

    plot_results(
        results,
        args.outdir,
        args.save_tiff,
        args.tiff_dpi,
    )
    print("[DONE]")


if __name__ == "__main__":
    main()
