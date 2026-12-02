#!/usr/bin/env python3
"""
Build the whole-ROI longitudinal input files for the Bayesian group x time models.

Each output row is one participant x time point x ROI, with the mean metric value
over the full JHU ICBM-DTI-81 ROI mask (binary atlas mask propagated to each
time point's template space; no effect-size thresholding). The rows are taken
from the cross-sectional whole-ROI extraction
(build_crosssectional_roi_means.py), which already carries covariates and
raw age at scan, and are split by metric:

    wholeROI_FA_longitudinal_input.csv
    wholeROI_FWFA_longitudinal_input.csv
    wholeROI_FD_longitudinal_input.csv

The source text of every row is copied unchanged, so values are not re-rounded.
Optionally, listed participants are excluded (--exclude-ids) and each metric is
restricted to participant x time point combinations available for all three
metrics (--common-across-metrics), so FA, FW-FA and FD models use the same sample.

Usage
-----
python build_wholeROI_longitudinal_inputs.py \
    --source /path/to/mTBI_Trondheim/normative_modelling_crosssectional_inputs_MRupdate/crosssectional_roi_means_all_metrics_long_with_raw_age_at_scan.csv \
    --outdir /path/to/mTBI_Trondheim/longitudinal_wholeROI_reanalysis_inputs \
    --exclude-ids 1158 --common-across-metrics

These are the settings used for the published analysis (530 participant x time
point combinations, identical across FA, FW-FA and FD).

Add --verify-against <folder with existing input files> to check that the rebuilt
files contain exactly the same rows as an earlier build (row order ignored).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

DEFAULT_METRICS = "FA:FA,FWFA:FWFA,FD:FD"   # output tag : value in the source 'metric' column


def parse_metric_map(text: str) -> dict[str, str]:
    mapping = {}
    for item in text.split(","):
        tag, _, label = item.partition(":")
        if not tag.strip() or not label.strip():
            sys.exit(f"Invalid --metrics entry: {item!r}")
        mapping[tag.strip()] = label.strip()
    return mapping


def read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        return header, list(reader)


def cells_equal(a: str, b: str, tol: float = 1e-9) -> bool:
    """Equal as text, or as numbers within a relative tolerance (floating-point formatting)."""
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return abs(x - y) <= tol * max(1.0, abs(x), abs(y))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--metrics", default=DEFAULT_METRICS,
                        help=f"Output tag:source label pairs (default {DEFAULT_METRICS!r}).")
    parser.add_argument("--exclude-ids", default="",
                        help="Comma-separated participant IDs to exclude, e.g. '1158'.")
    parser.add_argument("--common-across-metrics", action="store_true",
                        help="Keep only participant x time point combinations present for every metric.")
    parser.add_argument("--verify-against", type=Path, default=None)
    args = parser.parse_args()

    header, rows = read_rows(args.source)
    if "metric" not in header:
        sys.exit(f"'metric' column not found in {args.source}")
    metric_index = header.index("metric")
    available = Counter(row[metric_index] for row in rows)
    print(f"[source] {args.source}  ({len(rows)} rows)")
    print(f"[source] metrics available: {dict(available)}")

    metric_map = parse_metric_map(args.metrics)
    missing = [label for label in metric_map.values() if label not in available]
    if missing:
        sys.exit(f"Metric label(s) {missing} not in source. Set --metrics using the labels listed above.")

    subject_index = header.index("subject_id")
    timepoint_index = header.index("timepoint")
    key = lambda row: (row[subject_index], row[timepoint_index])

    excluded = {item.strip() for item in args.exclude_ids.split(",") if item.strip()}
    if excluded:
        before = len(rows)
        rows = [row for row in rows if row[subject_index] not in excluded]
        print(f"[filter] excluded participants {sorted(excluded)}: {before - len(rows)} rows removed")

    common = None
    if args.common_across_metrics:
        key_sets = [{key(row) for row in rows if row[metric_index] == label} for label in metric_map.values()]
        common = set.intersection(*key_sets)
        print(f"[filter] participant x time point combinations common to all metrics: {len(common)}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for tag, label in metric_map.items():
        subset = [row for row in rows if row[metric_index] == label and (common is None or key(row) in common)]
        out_path = args.outdir / f"wholeROI_{tag}_longitudinal_input.csv"
        with out_path.open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(subset)
        print(f"[saved] {out_path}  ({len(subset)} rows)")

        if args.verify_against:
            ref_path = args.verify_against / out_path.name
            ref_header, ref_rows = read_rows(ref_path)
            same_header = ref_header == header
            same_rows = Counter(map(tuple, ref_rows)) == Counter(map(tuple, subset))
            numerically_equal = False
            if same_header and not same_rows and len(ref_rows) == len(subset):
                roi_index = header.index("roi")
                full_key = lambda r: (r[subject_index], r[timepoint_index], r[roi_index])
                ref_by_key = {full_key(r): r for r in ref_rows}
                numerically_equal = all(
                    full_key(r) in ref_by_key and all(cells_equal(a, b) for a, b in zip(r, ref_by_key[full_key(r)]))
                    for r in subset
                )
            status = ("IDENTICAL" if (same_header and same_rows)
                      else "IDENTICAL within floating-point precision" if numerically_equal else "DIFFERENT")
            all_ok &= status.startswith("IDENTICAL")
            print(f"[verify] {tag}: {status}  (reference {len(ref_rows)} rows, rebuilt {len(subset)} rows,"
                  f" header {'matches' if same_header else 'differs'})")
            if not same_rows and same_header and not numerically_equal:
                ref_keys, new_keys = {key(r) for r in ref_rows}, {key(r) for r in subset}
                only_new, only_ref = sorted(new_keys - ref_keys), sorted(ref_keys - new_keys)
                ref_set = set(map(tuple, ref_rows))
                changed = sum(1 for r in subset if key(r) in ref_keys and tuple(r) not in ref_set)
                print(f"         only in rebuilt (participant, time point): {only_new[:12]}")
                print(f"         only in reference: {only_ref[:12]}")
                print(f"         rows with same participant/time point but different content: {changed}")

    if args.verify_against:
        print("[verify] ALL IDENTICAL" if all_ok else "[verify] DIFFERENCES FOUND")


if __name__ == "__main__":
    main()
