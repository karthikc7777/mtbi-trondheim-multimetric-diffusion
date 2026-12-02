#!/usr/bin/env python3
"""
Composite associations with 3-month GOSE.

This script parallels the 12-month GOSE composite-association analysis but
restricts the primary 3-month outcome analysis to imaging obtained at 72 hours
and 3 months. Twelve-month imaging is excluded because it post-dates the
3-month outcome.

Outcome coding
--------------
GOSE_bin (or an accepted alias):
    0 = GOSE <= 7
    1 = GOSE = 8

Effect direction
----------------
Positive Cliff's delta means a higher composite in the GOSE <=7 group.
AUC treats GOSE <=7 as the positive class.

Primary multiplicity family
---------------------------
3 metrics x 2 eligible imaging timepoints = 6 tests.

Inputs
------
--scores-csv must contain the previously constructed subject-level composite
scores, including:
    subject_id, roi_set, timepoint, metric, weighted_mean_aligned_z

The default ROI set is allROI_per_metric.

Outputs
-------
gose3_composite_results.csv
gose3_design_matrix_summary.csv
gose3_composite_figure.png
gose3_composite_figure.tiff  (with --save-tiff)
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

# Only imaging obtained by the 3-month outcome assessment is included.
TP_ORDER = ["00-admission", "03-months"]
TP_LABEL = {
    "00-admission": "72 h",
    "03-months": "3 m",
}
PRIMARY_FAMILY_SIZE = len(METRIC_ORDER) * len(TP_ORDER)

OUTCOME_COLUMN_CANDIDATES = [
    "GOSE_bin",
    "GOSE_3m_bin",
    "GOSE_3months_bin",
    "GOSE3m_bin",
]
RAW_GOSE_COLUMN_CANDIDATES = [
    "GOSE_3months",
    "GOSE3months",
    "GOSE_3m",
    "GOSE3m",
    "GOSE",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-csv", type=Path, required=True)
    parser.add_argument("--dm-72h", type=Path, required=True)
    parser.add_argument("--dm-3m", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("."))
    parser.add_argument("--roi-set", default="allROI_per_metric")
    parser.add_argument("--save-tiff", action="store_true")
    parser.add_argument("--tiff-dpi", type=int, default=600)
    return parser.parse_args()


def normalise_subject_id(series):
    """Normalise identifiers without assuming that all IDs are numeric."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def require_columns(df, required, source_name):
    missing = sorted(set(required).difference(df.columns))
    if missing:
        raise KeyError(f"{source_name} is missing required columns: {missing}")


def first_existing_column(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column
    lower_lookup = {str(column).lower(): column for column in df.columns}
    for column in candidates:
        match = lower_lookup.get(column.lower())
        if match is not None:
            return match
    return None


def load_composites(path, roi_set):
    df = pd.read_csv(path)
    require_columns(
        df,
        [
            "subject_id",
            "roi_set",
            "timepoint",
            "metric",
            "weighted_mean_aligned_z",
        ],
        str(path),
    )

    df = df.loc[
        df["roi_set"].eq(roi_set)
        & df["timepoint"].isin(TP_ORDER)
        & df["metric"].isin(METRIC_ORDER),
        [
            "subject_id",
            "timepoint",
            "metric",
            "weighted_mean_aligned_z",
        ],
    ].copy()

    df.rename(columns={"weighted_mean_aligned_z": "composite"}, inplace=True)
    df["subject_id"] = normalise_subject_id(df["subject_id"])
    df["composite"] = pd.to_numeric(df["composite"], errors="coerce")
    df = df.dropna(subset=["subject_id"])

    duplicated = df.duplicated(
        ["subject_id", "timepoint", "metric"], keep=False
    )
    if duplicated.any():
        examples = (
            df.loc[duplicated, ["subject_id", "timepoint", "metric"]]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            "Composite scores are not unique by subject_id x timepoint x "
            f"metric. Examples: {examples}"
        )

    if df.empty:
        raise ValueError(
            f"No composite rows remained for roi_set={roi_set!r}, "
            f"timepoints={TP_ORDER}, and metrics={METRIC_ORDER}."
        )

    observed_timepoints = set(df["timepoint"].dropna().unique())
    missing_timepoints = sorted(set(TP_ORDER).difference(observed_timepoints))
    if missing_timepoints:
        raise ValueError(
            "Composite data are missing eligible imaging timepoints: "
            f"{missing_timepoints}"
        )

    observed_metrics = set(df["metric"].dropna().unique())
    missing_metrics = sorted(set(METRIC_ORDER).difference(observed_metrics))
    if missing_metrics:
        raise ValueError(
            "Composite data are missing metrics: "
            f"{missing_metrics}"
        )

    return df


def load_gose3_design_matrix(path, label):
    dm = pd.read_csv(path)
    require_columns(
        dm,
        ["groups", "subject_id"],
        f"{label} design matrix ({path})",
    )

    outcome_column = first_existing_column(dm, OUTCOME_COLUMN_CANDIDATES)
    if outcome_column is None:
        raise KeyError(
            f"{label} design matrix ({path}) is missing a 3-month GOSE "
            f"binary column. Tried: {OUTCOME_COLUMN_CANDIDATES}"
        )

    dm = dm.copy()
    dm["groups"] = pd.to_numeric(dm["groups"], errors="coerce")
    dm = dm.loc[dm["groups"].eq(-1)].copy()
    dm["subject_id"] = normalise_subject_id(dm["subject_id"])
    dm["GOSE_3m_bin"] = pd.to_numeric(dm[outcome_column], errors="coerce")
    dm = dm.dropna(subset=["subject_id"])

    invalid = sorted(
        set(dm.loc[dm["GOSE_3m_bin"].notna(), "GOSE_3m_bin"].unique())
        - {0, 1}
    )
    if invalid:
        raise ValueError(
            f"{label}: 3-month GOSE binary outcome must contain only 0, 1, "
            f"or missing; found {invalid}."
        )

    raw_column = first_existing_column(dm, RAW_GOSE_COLUMN_CANDIDATES)
    if raw_column is not None:
        raw = pd.to_numeric(dm[raw_column], errors="coerce")
        observed = raw.notna() & dm["GOSE_3m_bin"].notna()
        expected = np.where(raw.eq(8), 1.0, 0.0)
        mismatch = observed & ~np.isclose(
            dm["GOSE_3m_bin"], expected, equal_nan=True
        )
        if mismatch.any():
            examples = dm.loc[
                mismatch,
                ["subject_id", raw_column, outcome_column],
            ].head(10)
            raise ValueError(
                f"{label}: inconsistent 3-month GOSE coding. Examples:\n"
                f"{examples.to_string(index=False)}"
            )

    outcome_nunique = (
        dm.dropna(subset=["GOSE_3m_bin"])
        .groupby("subject_id")["GOSE_3m_bin"]
        .nunique()
    )
    conflicts = outcome_nunique[outcome_nunique > 1]
    if not conflicts.empty:
        raise ValueError(
            f"{label}: conflicting 3-month GOSE values for "
            f"{len(conflicts)} participants. Examples: "
            f"{conflicts.index[:10].tolist()}"
        )

    duplicated = dm["subject_id"].duplicated(keep=False)
    if duplicated.any():
        duplicate_ids = dm.loc[duplicated, "subject_id"].unique().tolist()
        raise ValueError(
            f"{label}: duplicate mTBI participant rows were found. "
            f"Examples: {duplicate_ids[:10]}"
        )

    return dm[["subject_id", "GOSE_3m_bin"]].copy()


def validate_cross_matrix_outcomes(gose_dfs):
    """Ensure shared participants have the same 3-month outcome."""
    labels = list(gose_dfs)
    for index, left_label in enumerate(labels):
        left = gose_dfs[left_label].dropna(subset=["GOSE_3m_bin"])
        for right_label in labels[index + 1 :]:
            right = gose_dfs[right_label].dropna(subset=["GOSE_3m_bin"])
            shared = left.merge(
                right,
                on="subject_id",
                how="inner",
                suffixes=("_left", "_right"),
                validate="one_to_one",
            )
            mismatch = shared[
                ~np.isclose(
                    shared["GOSE_3m_bin_left"],
                    shared["GOSE_3m_bin_right"],
                )
            ]
            if not mismatch.empty:
                raise ValueError(
                    f"3-month GOSE disagrees between {left_label} and "
                    f"{right_label} for {len(mismatch)} shared participants. "
                    f"Examples: {mismatch['subject_id'].head(10).tolist()}"
                )


def design_matrix_summary(gose_dfs):
    rows = []
    for label, dm in gose_dfs.items():
        rows.append(
            {
                "imaging_timepoint": label,
                "n_mtbi_in_design_matrix": len(dm),
                "n_with_3m_GOSE": int(dm["GOSE_3m_bin"].notna().sum()),
                "n_GOSE_le_7": int(dm["GOSE_3m_bin"].eq(0).sum()),
                "n_GOSE_8": int(dm["GOSE_3m_bin"].eq(1).sum()),
                "n_missing_3m_GOSE": int(dm["GOSE_3m_bin"].isna().sum()),
            }
        )
    return pd.DataFrame(rows)


def apply_bh_planned_family(p_values, family_size):
    """Benjamini-Hochberg adjustment using the planned family size."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)

    if not valid.any():
        return q

    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order] * family_size / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)

    q_valid = np.empty_like(ranked)
    q_valid[order] = ranked
    q[valid] = q_valid
    return q


def compute_associations(composites, gose_dfs):
    dm_map = {
        "00-admission": gose_dfs["72 h"],
        "03-months": gose_dfs["3 m"],
    }

    rows = []
    for timepoint in TP_ORDER:
        gose = dm_map[timepoint]

        for metric in METRIC_ORDER:
            comp = composites.loc[
                composites["timepoint"].eq(timepoint)
                & composites["metric"].eq(metric),
                ["subject_id", "composite"],
            ]

            merged = gose.merge(
                comp,
                on="subject_id",
                how="inner",
                validate="one_to_one",
            ).dropna(subset=["GOSE_3m_bin", "composite"])

            poor = merged.loc[
                merged["GOSE_3m_bin"].eq(0), "composite"
            ].to_numpy(dtype=float)
            good = merged.loc[
                merged["GOSE_3m_bin"].eq(1), "composite"
            ].to_numpy(dtype=float)

            row = {
                "metric": metric,
                "timepoint_code": timepoint,
                "tp_label": TP_LABEL[timepoint],
                "n_total": len(merged),
                "n_poor_GOSE_le_7": len(poor),
                "n_good_GOSE_8": len(good),
                "mannwhitney_U_poor": np.nan,
                "cliffs_delta_poor_minus_good": np.nan,
                "auc_GOSE_le_7_positive": np.nan,
                "p_mw": np.nan,
                "estimable": False,
            }

            if len(poor) >= 3 and len(good) >= 3:
                # With the incomplete-recovery group first, U/(n_poor*n_good)
                # equals the AUC for GOSE <=7 as the positive outcome.
                u_poor, p_value = stats.mannwhitneyu(
                    poor,
                    good,
                    alternative="two-sided",
                    method="auto",
                )
                auc = u_poor / (len(poor) * len(good))
                delta = 2.0 * auc - 1.0

                row.update(
                    {
                        "mannwhitney_U_poor": float(u_poor),
                        "cliffs_delta_poor_minus_good": float(delta),
                        "auc_GOSE_le_7_positive": float(auc),
                        "p_mw": float(p_value),
                        "estimable": True,
                    }
                )

            rows.append(row)

    results = pd.DataFrame(rows)
    if len(results) != PRIMARY_FAMILY_SIZE:
        raise RuntimeError(
            f"Expected {PRIMARY_FAMILY_SIZE} primary tests, obtained "
            f"{len(results)}."
        )

    results["q_bh_6test_family"] = apply_bh_planned_family(
        results["p_mw"],
        family_size=PRIMARY_FAMILY_SIZE,
    )
    results["fdr_sig"] = results["q_bh_6test_family"].lt(0.05)

    estimable = results["estimable"]
    identity_error = (
        results.loc[estimable, "cliffs_delta_poor_minus_good"]
        - (
            2.0
            * results.loc[estimable, "auc_GOSE_le_7_positive"]
            - 1.0
        )
    ).abs()
    if (identity_error > 1e-12).any():
        raise RuntimeError("Internal AUC/Cliff's delta direction check failed.")

    return results


def add_significance_stars(axis, x_positions, values, significance):
    for x_value, value, is_significant in zip(
        x_positions, values, significance
    ):
        if not is_significant or not np.isfinite(value):
            continue

        if value >= 0:
            y = value + 0.025
            vertical_alignment = "bottom"
        else:
            y = value - 0.025
            vertical_alignment = "top"

        axis.text(
            x_value,
            y,
            "\u2605",
            ha="center",
            va=vertical_alignment,
            fontsize=10,
            fontweight="bold",
        )


def plot_results(results, outdir, save_tiff, tiff_dpi):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5))
    fig.suptitle(
        "Direction-aligned composite associations with 3-month GOSE\n"
        "(BH-FDR across 6 tests; 72-hour and 3-month imaging only)",
        fontsize=12,
        fontweight="bold",
    )

    x = np.arange(len(TP_ORDER))
    width = 0.22
    offsets = [-width, 0, width]

    for metric, offset in zip(METRIC_ORDER, offsets):
        subset = (
            results.loc[results["metric"].eq(metric)]
            .set_index("timepoint_code")
            .reindex(TP_ORDER)
        )

        delta = subset[
            "cliffs_delta_poor_minus_good"
        ].to_numpy(dtype=float)
        auc = subset["auc_GOSE_le_7_positive"].to_numpy(dtype=float)
        significant = subset["fdr_sig"].fillna(False).to_numpy(dtype=bool)

        axes[0].bar(
            x + offset,
            delta,
            width * 0.88,
            color=METRIC_COLOR[metric],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
            label=METRIC_LABEL[metric],
        )
        axes[1].bar(
            x + offset,
            auc,
            width * 0.88,
            color=METRIC_COLOR[metric],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
            label=METRIC_LABEL[metric],
        )

        add_significance_stars(axes[0], x + offset, delta, significant)
        add_significance_stars(axes[1], x + offset, auc, significant)

    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Cliff's delta (GOSE <=7 minus GOSE 8)")
    axes[0].set_ylim(-1.0, 1.0)
    axes[0].set_title("(A) Effect size", loc="left", fontweight="bold")

    axes[1].axhline(
        0.5,
        color="black",
        linewidth=0.8,
        linestyle="--",
        alpha=0.4,
    )
    axes[1].set_ylabel("AUC (GOSE <=7 as positive class)")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("(B) Discrimination", loc="left", fontweight="bold")

    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels([TP_LABEL[tp] for tp in TP_ORDER])
        axis.legend(frameon=False, fontsize=10)
        axis.grid(True, axis="y", alpha=0.2, linestyle=":")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.90])

    png_path = outdir / "gose3_composite_figure.png"
    fig.savefig(
        png_path,
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
    )
    print(f"[saved] {png_path}")

    if save_tiff:
        tiff_path = outdir / "gose3_composite_figure.tiff"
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

    print("[info] Outcome coding: 0 = GOSE <=7; 1 = GOSE 8")
    print("[info] Outcome assessment: 3 months")
    print("[info] Eligible imaging: 72 hours and 3 months only")
    print("[info] Loading composites...")
    composites = load_composites(args.scores_csv, args.roi_set)

    print("[info] Loading timepoint-specific design matrices...")
    gose_dfs = {
        "72 h": load_gose3_design_matrix(args.dm_72h, "72 h"),
        "3 m": load_gose3_design_matrix(args.dm_3m, "3 m"),
    }
    validate_cross_matrix_outcomes(gose_dfs)

    summary = design_matrix_summary(gose_dfs)
    summary_path = args.outdir / "gose3_design_matrix_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"[saved] {summary_path}")

    print("[info] Computing unadjusted composite associations...")
    results = compute_associations(composites, gose_dfs)

    result_path = args.outdir / "gose3_composite_results.csv"
    results.to_csv(result_path, index=False)
    print(f"[saved] {result_path}")

    display_columns = [
        "metric",
        "tp_label",
        "n_poor_GOSE_le_7",
        "n_good_GOSE_8",
        "cliffs_delta_poor_minus_good",
        "auc_GOSE_le_7_positive",
        "p_mw",
        "q_bh_6test_family",
        "fdr_sig",
    ]
    print("\n=== RESULTS ===")
    print(
        results[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6g}",
        )
    )

    print("[info] Plotting...")
    plot_results(
        results,
        args.outdir,
        args.save_tiff,
        args.tiff_dpi,
    )
    print("[DONE]")


if __name__ == "__main__":
    main()
