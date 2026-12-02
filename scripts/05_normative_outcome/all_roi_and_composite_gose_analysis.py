#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
normative_gose_mannwhitney_cliff_all43_MRupdate.py
==================================================

Full 43-ROI univariate outcome analysis for baseline-forward normative Z-scores.

Purpose
-------
For each metric × timepoint × ROI:
  - keep TBI/mTBI participants only
  - keep subjects with valid 3-month GOSE_bin
  - compare normative_z between GOSE 8 and GOSE <=7
  - compute Mann–Whitney U p-value
  - compute Cliff's delta effect size
  - compute AUC for poor outcome, using normative_z as the score
  - apply BH-FDR correction within each metric × timepoint family

GOSE coding
-----------
GOSE_bin:
  1 = GOSE 8
  0 = GOSE <=7

Cliff's delta:
  delta = P(GOSE8 Z > GOSE<=7 Z) - P(GOSE8 Z < GOSE<=7 Z)

Therefore:
  positive delta = GOSE 8 has higher normative_z
  negative delta = GOSE <=7 has higher normative_z

Important
---------
This script is the reviewer-safe "full ROI-wise" analysis:
  all 43 ROIs are tested before any top-N/candidate selection.

It is separate from:
  - top-15 candidate composite analyses
  - MaD analyses
  - ML analyses

Run
---
python normative_gose_mannwhitney_cliff_all43_MRupdate.py \
  --template-root /path/to/mTBI_Trondheim \
  --normative-csv /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/normative_zscores_all_metrics_long.csv \
  --outdir /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/outcome_associations_mannwhitney_cliff_all43

python all_roi_and_composite_gose_analysis.py \
  --template-root /path/to/mTBI_Trondheim \
  --normative-csv /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/normative_zscores_all_metrics_long.csv \
  --outdir /path/to/mTBI_Trondheim/normative_modelling_baseline_forward_crosssectional_MRupdate/outcome_associations_mannwhitney_cliff_all43 \
  --use-gose-from-normative-csv

Outputs
-------
outdir/
  normative_gose_mannwhitney_cliff_all_metrics.csv
  normative_gose_mannwhitney_cliff_FDR_q05.csv
  normative_gose_analysis_rows_TBI_only.csv
  gose_lookup_used.csv
  heatmap_cliffs_delta_GOSE8_vs_le7.png
  heatmap_cliffs_delta_GOSE8_vs_le7.tiff
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TP_INFO = {
    "00-admission": {
        "label": "72h",
        "design_tags": ["00admission", "00-admission", "00_admission"],
    },
    "03-months": {
        "label": "3m",
        "design_tags": ["03months", "03-months", "03_months"],
    },
    "12-months": {
        "label": "12m",
        "design_tags": ["12months", "12-months", "12_months"],
    },
}

TP_ORDER = ["00-admission", "03-months", "12-months"]
TP_LABELS = {"00-admission": "72h", "03-months": "3m", "12-months": "12m"}

METRIC_ORDER = ["FA", "FWFA", "FD"]
METRIC_ALIASES = {
    "FA": "FA",
    "FWFA": "FWFA",
    "FW-FA": "FWFA",
    "FA_fwe": "FWFA",
    "FA-FWE": "FWFA",
    "FAFWE": "FWFA",
    "FD": "FD",
}


def norm_metric(x) -> str:
    if pd.isna(x):
        return ""
    return METRIC_ALIASES.get(str(x).strip(), str(x).strip())


def normalise_subject_id(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = re.sub(r"^sub[-_]?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.(mif|nii|nii\.gz|csv)$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"_(FA|FA_fwe|fwe|FWFA|FAFWE|fd)$", "", s, flags=re.IGNORECASE)
    if s.endswith(".0"):
        s = s[:-2]
    return s


def first_existing_column(
    df: pd.DataFrame,
    candidates: Sequence[str],
    required: bool = True,
) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c

    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]

    if required:
        raise ValueError(f"Missing column. Tried {candidates}. Available: {list(df.columns)}")
    return None


def pick_existing_file(paths: Iterable[Path], label: str, required: bool = True) -> Optional[Path]:
    tried = []
    for p in paths:
        tried.append(p)
        if p.is_file():
            print(f"[info] {label}: {p}")
            return p

    if required:
        msg = f"Could not find {label}. Tried:\n" + "\n".join(f"  - {p}" for p in tried)
        raise FileNotFoundError(msg)

    return None


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    """
    Benjamini-Hochberg FDR correction.
    Returns q-values in original order.
    """
    pvals = np.asarray(pvals, dtype=float)
    qvals = np.full_like(pvals, np.nan, dtype=float)

    valid = np.isfinite(pvals)
    p = pvals[valid]
    if len(p) == 0:
        return qvals

    order = np.argsort(p)
    ranked = p[order]
    n = len(ranked)

    ranked_q = ranked * n / np.arange(1, n + 1)
    ranked_q = np.minimum.accumulate(ranked_q[::-1])[::-1]
    ranked_q = np.clip(ranked_q, 0, 1)

    q = np.empty_like(ranked_q)
    q[order] = ranked_q
    qvals[valid] = q

    return qvals


def design_candidates(template_root: Path, tp: str) -> List[Path]:
    """
    Candidate design matrices containing GOSE_bin.

    Uses FA design matrices as the GOSE lookup source because subject-level GOSE
    is metric-independent. Includes both original and newer clinical+GOSE names.
    """
    base = template_root / tp / "template_space" / "fod_template"
    names = []

    for tag in TP_INFO[tp]["design_tags"]:
        names.extend([
            # Newer clinical+GOSE files
            f"design_matrix_{tag}_modelarray_exluded_FA_v2_with_previousMTBI_PTA_cat_GCS_clean_GOSE_clean.csv",
            f"design_matrix_{tag}_modelarray_excluded_FA_v2_with_previousMTBI_PTA_cat_GCS_clean_GOSE_clean.csv",

            # Original GOSE files
            f"design_matrix_{tag}_modelarray_exluded_FA_v2_with_GOSE_bin.csv",
            f"design_matrix_{tag}_modelarray_excluded_FA_v2_with_GOSE_bin.csv",
            f"design_matrix_{tag}_modelarray_exluded_FA_with_GOSE_bin.csv",
            f"design_matrix_{tag}_modelarray_excluded_FA_with_GOSE_bin.csv",

            # Older/common-subject names
            f"design_matrix_{tag}_common_subjects_FA_with_MR_update_no1158_with_GOSE_bin.csv",
            f"design_matrix_{tag}_common_subjects_FA_with_MR_update_no1158.csv",

            # Fallback without GOSE, useful only if normative CSV already has GOSE
            f"design_matrix_{tag}_modelarray_exluded_FA_v2.csv",
            f"design_matrix_{tag}_modelarray_excluded_FA_v2.csv",
        ])

    out, seen = [], set()
    for n in names:
        if n not in seen:
            out.append(base / n)
            seen.add(n)

    return out


def infer_group_label_from_df(df: pd.DataFrame) -> pd.Series:
    """
    Return group labels from any of group_label, group_num, groups, or group.

    Assumed numeric coding:
      -1 = TBI/mTBI
       1 = Control
    """
    if "group_label" in df.columns:
        s = df["group_label"].astype(str)
        s_upper = s.str.upper()
        out = pd.Series(np.nan, index=df.index, dtype=object)
        out[s_upper.isin(["TBI", "MTBI", "MTBI/TBI", "PATIENT", "PATIENTS"])] = "TBI"
        out[s_upper.isin(["CONTROL", "CONTROLS", "HC"])] = "Control"

        # If not recognised, try numeric conversion of original labels.
        gnum = pd.to_numeric(df["group_label"], errors="coerce")
        out[gnum.eq(1)] = "Control"
        out[gnum.eq(-1)] = "TBI"
        out[out.isna()] = s[out.isna()]
        return out

    for col in ["group_num", "groups", "group", "Group", "GROUP"]:
        if col in df.columns:
            gnum = pd.to_numeric(df[col], errors="coerce")
            out = pd.Series(np.nan, index=df.index, dtype=object)
            out[gnum.eq(1)] = "Control"
            out[gnum.eq(-1)] = "TBI"

            # Preserve non-numeric labels where present.
            raw = df[col].astype(str)
            raw_upper = raw.str.upper()
            out[raw_upper.isin(["TBI", "MTBI", "MTBI/TBI", "PATIENT", "PATIENTS"])] = "TBI"
            out[raw_upper.isin(["CONTROL", "CONTROLS", "HC"])] = "Control"
            out[out.isna()] = raw[out.isna()]
            return out

    raise ValueError(
        "Need one of group_label, group_num, groups, or group columns "
        "in the normative CSV."
    )


def read_gose_lookup(template_root: Path) -> pd.DataFrame:
    """
    Build a subject-level GOSE lookup from design matrices.

    If the normative CSV also contains GOSE, this lookup is still used as the
    definitive source by default in main().
    """
    frames = []

    for tp in TP_ORDER:
        path = pick_existing_file(
            design_candidates(template_root, tp),
            f"{tp} GOSE/design matrix",
            required=False,
        )

        if path is None:
            print(f"[warning] No GOSE/design matrix found for {tp}; skipping.")
            continue

        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]

        sid_col = first_existing_column(
            df,
            ["subject_id", "subject", "id", "participant_id"],
            required=False,
        )

        if sid_col is None:
            src_col = first_existing_column(
                df,
                ["source_file", "filename", "file"],
                required=False,
            )
            if src_col is None:
                print(f"[warning] No subject_id/source_file in {path}; skipping.")
                continue
            df["subject_id"] = df[src_col].map(lambda x: normalise_subject_id(Path(str(x)).stem))
        else:
            df["subject_id"] = df[sid_col].map(normalise_subject_id)

        gose_col = first_existing_column(
            df,
            ["GOSE_bin", "gose_bin", "GOSE8_bin", "GOSE_8_bin"],
            required=False,
        )

        if gose_col is None:
            print(f"[warning] No GOSE_bin column in {path}; skipping.")
            continue

        gose_value_col = first_existing_column(
            df,
            ["GOSE_3months", "GOSE3months", "GOSE", "gose"],
            required=False,
        )

        try:
            group_label = infer_group_label_from_df(df)
        except Exception:
            group_label = pd.Series(np.nan, index=df.index, dtype=object)

        keep = pd.DataFrame({
            "subject_id": df["subject_id"],
            "GOSE_bin": pd.to_numeric(df[gose_col], errors="coerce"),
            "GOSE_source_timepoint": tp,
            "GOSE_source_file": path.name,
            "group_label_design": group_label,
        })

        if gose_value_col is not None:
            keep["GOSE_3months"] = pd.to_numeric(df[gose_value_col], errors="coerce")
        else:
            keep["GOSE_3months"] = np.nan

        keep = keep[keep["subject_id"].ne("")].copy()
        frames.append(keep)

    if not frames:
        raise RuntimeError(
            "No GOSE/design matrices with GOSE_bin were found. "
            "Either provide design matrices with GOSE_bin or use a normative CSV "
            "that already contains GOSE_bin and run with --use-gose-from-normative-csv."
        )

    all_lookup = pd.concat(frames, ignore_index=True)
    all_lookup["has_gose"] = all_lookup["GOSE_bin"].notna().astype(int)

    # Prefer rows with GOSE available. GOSE is 3-month GOSE and should be
    # subject-level, so any timepoint source should give the same answer.
    all_lookup = all_lookup.sort_values(
        ["subject_id", "has_gose"],
        ascending=[True, False],
    )

    lookup = (
        all_lookup
        .groupby("subject_id", as_index=False)
        .first()
        .drop(columns=["has_gose"])
    )

    chk = all_lookup.dropna(subset=["GOSE_bin"]).groupby("subject_id")["GOSE_bin"].nunique()
    conflicts = chk[chk > 1]
    if len(conflicts):
        print("[warning] Conflicting GOSE_bin labels found:")
        print(conflicts.head(20).to_string())

    print(f"[info] GOSE lookup subjects: {lookup.subject_id.nunique()}")
    print("[info] GOSE_bin counts in lookup:")
    print(lookup["GOSE_bin"].value_counts(dropna=False).sort_index().to_string())

    return lookup


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cliff's delta = P(x > y) - P(x < y).
    x = GOSE 8, y = GOSE <=7.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) == 0 or len(y) == 0:
        return np.nan

    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float((2.0 * u / (len(x) * len(y))) - 1.0)


def auc_poor_outcome(z_good: np.ndarray, z_poor: np.ndarray) -> dict:
    """
    AUC using normative_z as the score, label 1 = GOSE <=7.

    auc_poor_outcome:
      AUC > 0.5 means higher normative_z predicts poor outcome.
      AUC < 0.5 means lower normative_z predicts poor outcome.

    auc_best_direction:
      max(AUC, 1-AUC), ignoring direction.
    """
    from sklearn.metrics import roc_auc_score

    z_good = np.asarray(z_good, dtype=float)
    z_poor = np.asarray(z_poor, dtype=float)
    z_good = z_good[np.isfinite(z_good)]
    z_poor = z_poor[np.isfinite(z_poor)]

    if len(z_good) == 0 or len(z_poor) == 0:
        return {"auc_poor_outcome": np.nan, "auc_best_direction": np.nan}

    scores = np.concatenate([z_good, z_poor])
    labels = np.concatenate([np.zeros(len(z_good)), np.ones(len(z_poor))])

    try:
        auc = float(roc_auc_score(labels, scores))
        return {"auc_poor_outcome": auc, "auc_best_direction": max(auc, 1.0 - auc)}
    except Exception:
        return {"auc_poor_outcome": np.nan, "auc_best_direction": np.nan}


def analyse_one_roi(sub: pd.DataFrame, min_per_group: int) -> dict:
    d = sub.dropna(subset=["normative_z", "GOSE_bin"]).copy()
    d["GOSE_bin"] = pd.to_numeric(d["GOSE_bin"], errors="coerce")
    d = d[d["GOSE_bin"].isin([0, 1])].copy()

    z_good = d.loc[d["GOSE_bin"].eq(1), "normative_z"].to_numpy(float)  # GOSE 8
    z_poor = d.loc[d["GOSE_bin"].eq(0), "normative_z"].to_numpy(float)  # GOSE <=7

    out = {
        "n_total": len(d),
        "n_gose8": len(z_good),
        "n_gose_le7": len(z_poor),
        "mean_z_gose8": np.nanmean(z_good) if len(z_good) else np.nan,
        "mean_z_gose_le7": np.nanmean(z_poor) if len(z_poor) else np.nan,
        "median_z_gose8": np.nanmedian(z_good) if len(z_good) else np.nan,
        "median_z_gose_le7": np.nanmedian(z_poor) if len(z_poor) else np.nan,
        "mean_diff_gose8_minus_le7": (
            np.nanmean(z_good) - np.nanmean(z_poor)
            if len(z_good) and len(z_poor) else np.nan
        ),
        "cliffs_delta_gose8_vs_le7": cliffs_delta(z_good, z_poor),
        "mw_u": np.nan,
        "mw_p": np.nan,
        "test_status": "not_run",
    }

    out.update(auc_poor_outcome(z_good, z_poor))

    if len(z_good) < min_per_group or len(z_poor) < min_per_group:
        out["test_status"] = f"too_few_per_group:min_per_group={min_per_group}"
        return out

    try:
        mw = stats.mannwhitneyu(z_good, z_poor, alternative="two-sided")
        out["mw_u"] = float(mw.statistic)
        out["mw_p"] = float(mw.pvalue)
        out["test_status"] = "ok"
    except Exception as e:
        out["test_status"] = f"failed:{type(e).__name__}:{str(e)[:120]}"

    return out


def fdr_within_metric_timepoint(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["mw_q"] = np.nan

    for (metric, tp), idx in out.groupby(["metric", "timepoint"]).groups.items():
        p = out.loc[idx, "mw_p"].astype(float).to_numpy()
        q = bh_fdr(p)
        out.loc[idx, "mw_q"] = q

    return out


def save_heatmap(
    df: pd.DataFrame,
    outdir: Path,
    value_col: str,
    title: str,
    fname: str,
    vmin: float,
    vmax: float,
) -> None:
    metrics = [m for m in METRIC_ORDER if m in set(df["metric"])]
    rois = sorted(df["roi"].dropna().unique())

    if not metrics or not rois:
        print("[warning] No data available for heatmap.")
        return

    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(4.2 * len(metrics), max(8, 0.22 * len(rois) + 2)),
        squeeze=False,
        sharey=True,
    )

    im = None
    for j, metric in enumerate(metrics):
        ax = axes[0, j]
        mat = (
            df[df["metric"].eq(metric)]
            .pivot_table(index="roi", columns="timepoint", values=value_col, aggfunc="mean")
            .reindex(index=rois, columns=TP_ORDER)
        )

        im = ax.imshow(mat.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(metric, fontweight="bold", fontsize=11)
        ax.set_xticks(range(len(TP_ORDER)))
        ax.set_xticklabels([TP_LABELS[t] for t in TP_ORDER], rotation=45, ha="right", fontsize=9)

        if j == 0:
            ax.set_yticks(range(len(rois)))
            ax.set_yticklabels(rois, fontsize=7)
        else:
            ax.set_yticks(range(len(rois)))
            ax.set_yticklabels([])

        # Star FDR-significant tests
        sub = df[df["metric"].eq(metric)].copy()
        for _, row in sub.iterrows():
            if pd.notna(row.get("mw_q")) and row["mw_q"] < 0.05:
                try:
                    y = rois.index(row["roi"])
                    x = TP_ORDER.index(row["timepoint"])
                    ax.text(x, y, "★", ha="center", va="center", color="black", fontsize=7)
                except ValueError:
                    pass

    fig.suptitle(title, fontweight="bold", fontsize=13, x=0.5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, pad=0.02)
    cbar.set_label(value_col)

    # Use subplots_adjust instead of tight_layout to avoid warning with colorbar.
    fig.subplots_adjust(left=0.22, right=0.90, bottom=0.12, top=0.88, wspace=0.10)

    png = outdir / f"{fname}.png"
    tiff = outdir / f"{fname}.tiff"

    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(tiff, dpi=300, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    print(f"[saved] {png}")
    print(f"[saved] {tiff}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--template-root",
        default="/path/to/mTBI_Trondheim",
    )
    ap.add_argument(
        "--long-root",
        default="/path/to/mTBI_Trondheim/longitudinal",
    )
    ap.add_argument(
        "--normative-csv",
        default=None,
        help=(
            "Default: <template-root>/normative_modelling_baseline_forward_crosssectional_MRupdate/"
            "normative_zscores_all_metrics_long.csv"
        ),
    )
    ap.add_argument(
        "--outdir",
        default=None,
        help="Default: <normative folder>/outcome_associations_mannwhitney_cliff_all43",
    )
    ap.add_argument("--min-per-group", type=int, default=5)
    ap.add_argument(
        "--use-gose-from-normative-csv",
        action="store_true",
        help=(
            "Use GOSE_bin already present in normative CSV instead of merging from design matrices. "
            "Default is to merge from design matrices."
        ),
    )
    args = ap.parse_args()

    template_root = Path(args.template_root)
    long_root = Path(args.long_root)

    normative_csv = Path(args.normative_csv) if args.normative_csv else (
        template_root
        / "normative_modelling_baseline_forward_crosssectional_MRupdate"
        / "normative_zscores_all_metrics_long.csv"
    )

    outdir = Path(args.outdir) if args.outdir else normative_csv.parent / "outcome_associations_mannwhitney_cliff_all43"
    outdir.mkdir(parents=True, exist_ok=True)

    print("=== Full 43-ROI normative Z-score GOSE association analysis ===")
    print(f"template_root : {template_root}")
    print(f"long_root     : {long_root}")
    print(f"normative_csv : {normative_csv}")
    print(f"outdir        : {outdir}")
    print(f"min_per_group : {args.min_per_group}")
    print("===============================================================")

    if not normative_csv.is_file():
        raise FileNotFoundError(f"Normative CSV not found: {normative_csv}")

    z = pd.read_csv(normative_csv)
    z.columns = [str(c).strip() for c in z.columns]

    required_z = {"subject_id", "metric", "timepoint", "roi", "normative_z"}
    missing_z = required_z - set(z.columns)
    if missing_z:
        raise ValueError(f"Normative CSV missing required columns {missing_z}. Available: {list(z.columns)}")

    z["subject_id"] = z["subject_id"].map(normalise_subject_id)
    z["metric"] = z["metric"].map(norm_metric)
    z["normative_z"] = pd.to_numeric(z["normative_z"], errors="coerce")

    if "group_label" not in z.columns:
        z["group_label"] = infer_group_label_from_df(z)

    z["group_label"] = z["group_label"].astype(str)

    if args.use_gose_from_normative_csv:
        if "GOSE_bin" not in z.columns:
            raise ValueError("--use-gose-from-normative-csv was set, but GOSE_bin is not in normative CSV.")

        df = z.copy()
        df["GOSE_bin"] = pd.to_numeric(df["GOSE_bin"], errors="coerce")

        if "GOSE_3months" not in df.columns:
            df["GOSE_3months"] = np.nan

        gose_lookup = (
            df[["subject_id", "GOSE_bin", "GOSE_3months"]]
            .drop_duplicates(subset=["subject_id"])
            .copy()
        )
        gose_lookup["GOSE_source_timepoint"] = "normative_csv"
        gose_lookup["GOSE_source_file"] = normative_csv.name

    else:
        gose_lookup = read_gose_lookup(template_root)

        # Drop GOSE-like columns from normative CSV before merge to avoid suffixes.
        existing_gose_cols = [
            c for c in z.columns
            if c.upper().startswith("GOSE")
            or c in {
                "gose_source_timepoint",
                "gose_source_file",
                "GOSE_source_timepoint",
                "GOSE_source_file",
            }
        ]

        if existing_gose_cols:
            print(f"[info] Dropping existing GOSE-like columns from normative CSV before merge: {existing_gose_cols}")
            z = z.drop(columns=existing_gose_cols)

        df = z.merge(
            gose_lookup[["subject_id", "GOSE_bin", "GOSE_3months", "GOSE_source_timepoint", "GOSE_source_file"]],
            on="subject_id",
            how="left",
            validate="many_to_one",
        )

    gose_lookup_path = outdir / "gose_lookup_used.csv"
    gose_lookup.to_csv(gose_lookup_path, index=False)
    print(f"[saved] {gose_lookup_path}")

    if "GOSE_bin" not in df.columns:
        candidates = [c for c in df.columns if c.startswith("GOSE_bin")]
        if candidates:
            print(f"[warning] GOSE_bin was not plain after merge. Using {candidates[0]} as GOSE_bin.")
            df["GOSE_bin"] = df[candidates[0]]
        else:
            raise KeyError(f"GOSE_bin not found. Available columns: {list(df.columns)}")

    df["GOSE_bin"] = pd.to_numeric(df["GOSE_bin"], errors="coerce")

    df_tbi = df[df["group_label"].astype(str).str.upper().isin(["TBI", "MTBI", "MTBI/TBI"])].copy()
    df_tbi = df_tbi.dropna(subset=["GOSE_bin", "normative_z"]).copy()
    df_tbi = df_tbi[df_tbi["GOSE_bin"].isin([0, 1])].copy()

    print("\n[info] TBI outcome-analysis dataset:")
    print(df_tbi[["subject_id", "GOSE_bin"]].drop_duplicates()["GOSE_bin"].value_counts(dropna=False).sort_index().to_string())
    print(f"subjects with GOSE: {df_tbi.subject_id.nunique()}")
    print(f"rows: {len(df_tbi)}")

    rows = []
    for (metric, tp, roi), sub in df_tbi.groupby(["metric", "timepoint", "roi"], sort=True):
        res = analyse_one_roi(sub, min_per_group=args.min_per_group)
        res.update({
            "metric": metric,
            "timepoint": tp,
            "timepoint_label": TP_LABELS.get(tp, tp),
            "roi": roi,
        })
        rows.append(res)

    res = pd.DataFrame(rows)
    res = fdr_within_metric_timepoint(res)

    res["direction_cliff"] = np.where(
        res["cliffs_delta_gose8_vs_le7"] > 0,
        "GOSE8 higher Z",
        np.where(
            res["cliffs_delta_gose8_vs_le7"] < 0,
            "GOSE<=7 higher Z",
            "no difference",
        ),
    )

    res["fdr_q05"] = res["mw_q"] < 0.05
    res["fdr_q10"] = res["mw_q"] < 0.10

    res = res.sort_values(["metric", "timepoint", "mw_p", "roi"]).reset_index(drop=True)

    all_path = outdir / "normative_gose_mannwhitney_cliff_all_metrics.csv"
    sig_path = outdir / "normative_gose_mannwhitney_cliff_FDR_q05.csv"
    rows_path = outdir / "normative_gose_analysis_rows_TBI_only.csv"

    res.to_csv(all_path, index=False)
    res[res["fdr_q05"]].to_csv(sig_path, index=False)
    df_tbi.to_csv(rows_path, index=False)

    print(f"\n[saved] {all_path}")
    print(f"[saved] {sig_path}")
    print(f"[saved] {rows_path}")

    print("\n[info] Number of ROI tests per metric × timepoint:")
    print(
        res.groupby(["metric", "timepoint"])
        .size()
        .reset_index(name="n_roi_tests")
        .to_string(index=False)
    )

    print("\n[info] FDR significant counts q<0.05:")
    print(
        res.groupby(["metric", "timepoint"])["fdr_q05"]
        .sum()
        .reset_index(name="n_fdr_q05")
        .to_string(index=False)
    )

    print("\n[info] Top 20 uncorrected results:")
    cols = [
        "metric", "timepoint_label", "roi", "n_gose8", "n_gose_le7",
        "cliffs_delta_gose8_vs_le7", "auc_best_direction", "mw_p", "mw_q",
        "direction_cliff",
    ]
    print(res[cols].sort_values("mw_p").head(20).to_string(index=False))

    save_heatmap(
        res,
        outdir,
        value_col="cliffs_delta_gose8_vs_le7",
        title="Full 43-ROI GOSE associations: Cliff's delta\npositive = GOSE 8 has higher normative Z",
        fname="heatmap_cliffs_delta_GOSE8_vs_le7",
        vmin=-0.6,
        vmax=0.6,
    )

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
