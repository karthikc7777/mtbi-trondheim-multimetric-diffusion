#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# 00-admission FA-FWE voxel-wise ModelArray
#
# - FA_fwe ONLY
# - JHU ROI masks in FA-template space
# - Adjusted for MR_update
# - Subject 1158 explicitly excluded
# - Writes ONLY to:
#
#   JHU_space/JHU_voxels_FWE/voxel_data_roi_fwe_MRupdate/
#
# - Does NOT use or modify:
#
#   JHU_space/JHU_fixels_raw_FAreg/
#
# ============================================================================
#
# Expected input FA-FWE images:
#
#   <BASE>/JHU_space/JHU_voxels_FWE/voxel_data_fwe/FA_fwe/
#       1001_FA.nii.gz
#       1005_FA.nii.gz
#       ...
#
# Expected JHU masks:
#
#   <BASE>/JHU_space/FA_ROIs/nii/
#       ACR_l_FAtemplate_bin.nii.gz
#       ...
#
# Expected output:
#
#   <BASE>/JHU_space/JHU_voxels_FWE/voxel_data_roi_fwe_MRupdate/
#       ACR_l/
#           cohort_FA_fwe_ACR_l_MRupdate.csv
#           FA_fwe_ACR_l_MRupdate.h5
#           FA_fwe_stats_ACR_l_MRupdate/
#       ...
#
# ============================================================================


# ============================================================================
# CSD3 / HPC setup
# ============================================================================

CONDA_SH="${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"

if [[ ! -f "$CONDA_SH" ]]; then
    echo "❌ Cannot find conda.sh at:"
    echo "   $CONDA_SH"
    echo
    echo "Edit CONDA_SH near the top of this script if necessary."
    exit 1
fi


module load mrtrix || {
    echo "❌ Could not load MRtrix module"
    exit 1
}


set +u
source "$CONDA_SH"

conda activate modelarray || {
    echo "❌ Could not activate conda environment: modelarray"
    exit 1
}
set -u


cleanup_conda() {
    set +u
    conda deactivate >/dev/null 2>&1 || true
    set -u
}

trap cleanup_conda EXIT


# ============================================================================
# Environment checks
# ============================================================================

echo
echo "============================================================"
echo "Environment checks"
echo "============================================================"

which convoxel || {
    echo "❌ convoxel not found."
    exit 1
}

which volumestats_write || {
    echo "❌ volumestats_write not found."
    exit 1
}

which Rscript || {
    echo "❌ Rscript not found."
    exit 1
}

which mrconvert || {
    echo "❌ mrconvert not found after loading MRtrix."
    exit 1
}

which mrcalc || {
    echo "❌ mrcalc not found after loading MRtrix."
    exit 1
}


echo
mrconvert -version


echo
Rscript -e "
library(ModelArray)
cat(
    'ModelArray version:',
    as.character(packageVersion('ModelArray')),
    '\n'
)
"


echo
python3 - <<'PYCHK'
import numpy
import h5py
import pandas
print("Python packages OK: numpy, h5py, pandas")
PYCHK


# ============================================================================
# CONFIGURATION
# ============================================================================

TEMPLATE_ROOT="/path/to/mTBI_Trondheim"

TP="00-admission"

BASE="${TEMPLATE_ROOT}/${TP}/template_space/fod_template"


# ----------------------------------------------------------------------------
# Correct FA-FWE branch
# ----------------------------------------------------------------------------

FWE_ROOT="${BASE}/JHU_space/JHU_voxels_FWE"

FAFWE_NII_DIR="${FWE_ROOT}/voxel_data_fwe/FA_fwe"


# ----------------------------------------------------------------------------
# JHU masks
# ----------------------------------------------------------------------------

JHU_VOX_ROOT="${BASE}/JHU_space/FA_ROIs/nii"


# ----------------------------------------------------------------------------
# Design matrix
#
# This is the admission equivalent of the v2 design matrices used in the
# existing workflow.
#
# The script will explicitly check that MR_update is present.
# Subject 1158 will be excluded below even if still present in this CSV.
# ----------------------------------------------------------------------------

PHENO_CSV="${BASE}/design_matrix_00admission_modelarray_exluded_FA_v2.csv"


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------

OUT_SUFFIX="_MRupdate"

ROI_ROOT_BASE="${FWE_ROOT}/voxel_data_roi_fwe${OUT_SUFFIX}"


# Explicit exclusion list
EXCLUDE_IDS=("1158")


# ============================================================================
# SAFETY CHECKS
# ============================================================================

echo
echo "============================================================"
echo "00-admission FA-FWE ModelArray"
echo "============================================================"

echo "TEMPLATE_ROOT   : $TEMPLATE_ROOT"
echo "TP              : $TP"
echo "BASE            : $BASE"
echo "FWE_ROOT        : $FWE_ROOT"
echo "FAFWE_NII_DIR   : $FAFWE_NII_DIR"
echo "JHU_VOX_ROOT    : $JHU_VOX_ROOT"
echo "PHENO_CSV       : $PHENO_CSV"
echo "ROI_ROOT_BASE   : $ROI_ROOT_BASE"
echo "Excluded IDs    : ${EXCLUDE_IDS[*]}"

echo "============================================================"
echo


# Absolutely prevent accidental use of the fixel tree

if [[ "$FWE_ROOT" == *"JHU_fixels_raw_FAreg"* ]]; then
    echo "❌ SAFETY STOP"
    echo "FWE_ROOT points into JHU_fixels_raw_FAreg."
    exit 1
fi

if [[ "$ROI_ROOT_BASE" == *"JHU_fixels_raw_FAreg"* ]]; then
    echo "❌ SAFETY STOP"
    echo "Output points into JHU_fixels_raw_FAreg."
    exit 1
fi


[[ -d "$BASE" ]] || {
    echo "❌ BASE not found:"
    echo "$BASE"
    exit 1
}

[[ -d "$FWE_ROOT" ]] || {
    echo "❌ FWE root not found:"
    echo "$FWE_ROOT"
    exit 1
}

[[ -d "$FAFWE_NII_DIR" ]] || {
    echo "❌ FA-FWE image directory not found:"
    echo "$FAFWE_NII_DIR"
    exit 1
}

[[ -d "$JHU_VOX_ROOT" ]] || {
    echo "❌ JHU mask directory not found:"
    echo "$JHU_VOX_ROOT"
    exit 1
}

[[ -f "$PHENO_CSV" ]] || {
    echo "❌ Design matrix not found:"
    echo "$PHENO_CSV"
    echo
    echo "Available admission design matrices:"
    find "$BASE" -maxdepth 1 -type f \
        -name 'design_matrix_00admission*.csv' \
        -print | sort
    exit 1
}


mkdir -p "$ROI_ROOT_BASE"


# ============================================================================
# Count raw FA-FWE images and masks
# ============================================================================

N_FA=$(find "$FAFWE_NII_DIR" \
    -maxdepth 1 \
    -type f \
    -name '*_FA.nii.gz' \
    | wc -l)

N_MASK=$(find "$JHU_VOX_ROOT" \
    -maxdepth 1 \
    -type f \
    -name '*_FAtemplate_bin.nii.gz' \
    | wc -l)


echo "FA-FWE images found : $N_FA"
echo "JHU masks found     : $N_MASK"

if [[ "$N_FA" -eq 0 ]]; then
    echo "❌ No FA-FWE images found."
    exit 1
fi

if [[ "$N_MASK" -eq 0 ]]; then
    echo "❌ No JHU masks found."
    exit 1
fi

echo


# ============================================================================
# Check design matrix
# ============================================================================

echo "============================================================"
echo "Checking design matrix"
echo "============================================================"


python3 - "$PHENO_CSV" <<'PY'
import sys
import os
import re
import pandas as pd

csv_path = sys.argv[1]

df = pd.read_csv(csv_path)

print("CSV:")
print(csv_path)
print()

print("Rows:", len(df))
print()

print("Columns:")
print(list(df.columns))
print()


# --------------------------------------------------------------------------
# Group
# --------------------------------------------------------------------------

group_candidates = [
    "group",
    "groups",
    "Group",
    "GROUP",
]

gcols = [c for c in group_candidates if c in df.columns]

if not gcols:
    raise SystemExit("❌ Could not find group/groups column.")

gcol = gcols[0]

print("Group column:", gcol)
print("Group counts:")
print(df[gcol].value_counts(dropna=False).sort_index())
print()


# --------------------------------------------------------------------------
# MR update
# --------------------------------------------------------------------------

mr_candidates = [
    "MR_update",
    "mr_update",
    "MRI_update",
    "MRupdate",
    "mri_update",
]

mr_cols = [c for c in mr_candidates if c in df.columns]

if not mr_cols:
    raise SystemExit(
        "❌ Could not find an MR_update column in the design matrix."
    )

mr_col = mr_cols[0]

mr = pd.to_numeric(df[mr_col], errors="coerce")

if mr.isna().any():
    print(df.loc[mr.isna()].head())
    raise SystemExit(
        "❌ MR_update contains missing/non-numeric values."
    )

print("MR-update column:", mr_col)
print("MR-update counts:")
print(mr.value_counts(dropna=False).sort_index())
print()


# --------------------------------------------------------------------------
# Sex
# --------------------------------------------------------------------------

if "sex" not in df.columns and "sex_binary" not in df.columns:
    raise SystemExit(
        "❌ Could not find sex or sex_binary."
    )


# --------------------------------------------------------------------------
# Age
# --------------------------------------------------------------------------

raw_age = all(c in df.columns for c in ["age", "age2"])
z_age   = all(c in df.columns for c in ["age_z", "age2_z"])

if not raw_age and not z_age:
    raise SystemExit(
        "❌ Need either age + age2 OR age_z + age2_z."
    )

if raw_age:
    print("Age specification: age + age2")
else:
    print("Age specification: age_z + age2_z")

print()


# --------------------------------------------------------------------------
# Check whether 1158 exists in design matrix
# --------------------------------------------------------------------------

def normalize_sid(x):
    x = str(x).strip()
    x = re.sub(r"\.0$", "", x)
    return x


sid = None

if "subject_id" in df.columns:
    sid = df["subject_id"].map(normalize_sid)

elif "source_file" in df.columns:

    def from_source(x):
        x = str(x).strip()

        name = os.path.basename(x)

        name = re.sub(
            r"\.(mif|nii(\.gz)?)$",
            "",
            name,
            flags=re.I,
        )

        return normalize_sid(name)

    sid = df["source_file"].map(from_source)


if sid is None:
    print("⚠️ Could not directly inspect subject IDs in design matrix.")
else:
    n1158 = int((sid == "1158").sum())

    print("Subject 1158 rows in design matrix:", n1158)

    if n1158:
        print(
            "✓ 1158 is present in the design matrix but WILL BE "
            "EXCLUDED during cohort construction."
        )
    else:
        print("✓ 1158 is already absent from the design matrix.")

print()
print("✓ Design matrix checks passed.")
PY


echo


# ============================================================================
# Helper: ModelArray.lm
# ============================================================================

run_voxel_lm() {

    local H5="$1"
    local CSV_ROI="$2"
    local METRIC="$3"
    local OUTDIR="$4"

    H5_PATH="$H5" \
    CSV_PATH="$CSV_ROI" \
    METRIC="$METRIC" \
    OUTDIR="$OUTDIR" \
    Rscript --vanilla - <<'EOF'

suppressPackageStartupMessages({

    library(ModelArray)

    if (!requireNamespace("rhdf5", quietly = TRUE)) {
        stop("Need R package 'rhdf5'")
    }

    library(rhdf5)
})


h5     <- Sys.getenv("H5_PATH")
csv    <- Sys.getenv("CSV_PATH")
metric <- Sys.getenv("METRIC")
outdir <- Sys.getenv("OUTDIR")


ph <- read.csv(
    csv,
    check.names = FALSE
)

nms <- names(ph)


# --------------------------------------------------------------------------
# Group
# --------------------------------------------------------------------------

grp_col <- c(
    "group",
    "groups",
    "Group",
    "GROUP"
)

grp_col <- grp_col[grp_col %in% nms]

stopifnot(length(grp_col) >= 1)


if (!"group" %in% nms) {
    ph[["group"]] <- ph[[grp_col[1]]]
}

ph[["group"]] <- as.numeric(ph[["group"]])


# --------------------------------------------------------------------------
# Sex
# --------------------------------------------------------------------------

if (!"sex" %in% nms && "sex_binary" %in% nms) {
    ph[["sex"]] <- ph[["sex_binary"]]
}

if (!"sex" %in% names(ph)) {
    stop("Could not find sex or sex_binary column.")
}


# --------------------------------------------------------------------------
# MR update
# --------------------------------------------------------------------------

mr_col <- c(
    "MR_update",
    "mr_update",
    "MRI_update",
    "MRupdate",
    "mri_update"
)

mr_col <- mr_col[mr_col %in% names(ph)]


if (length(mr_col) < 1) {
    stop("MR_update column not found in cohort CSV.")
}


if (!"MR_update" %in% names(ph)) {
    ph[["MR_update"]] <- ph[[mr_col[1]]]
}


ph[["MR_update"]] <- as.numeric(ph[["MR_update"]])


if (any(is.na(ph[["MR_update"]]))) {
    stop("MR_update contains missing/NA values.")
}


message(
    "  • MR_update counts: ",
    paste(
        names(table(ph[["MR_update"]])),
        as.integer(table(ph[["MR_update"]])),
        sep = "=",
        collapse = ", "
    )
)


# --------------------------------------------------------------------------
# Formula
# --------------------------------------------------------------------------

use_age2 <- all(
    c("age", "age2") %in% names(ph)
)

use_age_z2 <- all(
    c("age_z", "age2_z") %in% names(ph)
)


fm <- NULL


if (use_age2) {

    fm <- as.formula(
        paste0(
            metric,
            " ~ group + age + age2 + sex + MR_update"
        )
    )

    message(
        "  • Using formula: ",
        deparse(fm)
    )
}


if (is.null(fm) && use_age_z2) {

    fm <- as.formula(
        paste0(
            metric,
            " ~ group + age_z + age2_z + sex + MR_update"
        )
    )

    message(
        "  • Using formula: ",
        deparse(fm)
    )
}


#if (is.null(fm)) {
#    stop(
#        "Could not find expected age/age2 "
#        "or age_z/age2_z columns."
#    )
#}

if (is.null(fm)) {
    stop("Could not find expected age/age2 or age_z/age2_z columns.")
}

# --------------------------------------------------------------------------
# Find scalar type
# --------------------------------------------------------------------------

scalars <- tryCatch(
    ModelArray::availableScalarTypes(h5),
    error = function(e) character()
)


if (!length(scalars)) {

    ls <- rhdf5::h5ls(h5)

    scalars <- unique(
        ls$name[ls$group == "/scalars"]
    )
}


stopifnot(length(scalars) > 0)


pick <- NULL


if (metric %in% scalars) {
    pick <- metric
}


if (is.null(pick)) {

    cand <- scalars[
        grep(
            metric,
            scalars,
            ignore.case = TRUE
        )
    ]

    if (length(cand)) {
        pick <- cand[[1]]
    }
}


if (is.null(pick)) {
    pick <- scalars[[1]]
}


message(
    "  • Using scalar type: ",
    pick
)


# --------------------------------------------------------------------------
# ModelArray object
# --------------------------------------------------------------------------

ma <- ModelArray(
    h5,
    scalar_types = pick
)


lm_formals <- names(
    formals(ModelArray::ModelArray.lm)
)


args <- list(
    formula = fm,
    scalar = pick
)


if ("data" %in% lm_formals) {

    args[["data"]] <- ma

} else if ("object" %in% lm_formals) {

    args[["object"]] <- ma

} else {

    stop(
        "ModelArray.lm expects 'data' or 'object'"
    )
}


if ("phenotypes" %in% lm_formals) {

    args[["phenotypes"]] <- ph

} else if ("ph" %in% lm_formals) {

    args[["ph"]] <- ph

} else {

    args[["phenotypes"]] <- ph
}


if ("n_cores" %in% lm_formals) {
    args[["n_cores"]] <- 1
}

if ("cores" %in% lm_formals) {
    args[["cores"]] <- 1
}


# --------------------------------------------------------------------------
# Run model
# --------------------------------------------------------------------------

res_df <- do.call(
    ModelArray::ModelArray.lm,
    args
)


dir.create(
    outdir,
    showWarnings = FALSE,
    recursive = TRUE
)


writeResults(
    h5,
    df.output = res_df,
    analysis_name = "results_lm"
)

EOF
}


# ============================================================================
# Helper: patch HDF5 result metadata for volumestats_write
# ============================================================================

patch_h5_colnames() {

    local H5="$1"

    echo "  ▶ Patching HDF5 result metadata"

    H5_PATH="$H5" python3 - <<'PY'

import os
import h5py
import numpy as np


h5_path = os.environ["H5_PATH"]


with h5py.File(h5_path, "r+") as h5:

    results_path = (
        "/results/results_lm/results_matrix"
    )

    colnames_path = (
        "/results/results_lm/column_names"
    )


    if results_path not in h5:

        print("Available HDF5 items:")

        def visitor(name, obj):
            print(name)

        h5.visititems(visitor)

        raise RuntimeError(
            f"Could not find {results_path}"
        )


    results_matrix = h5[results_path]


    if colnames_path in h5:

        raw = h5[colnames_path][()]

        colnames = [
            x.decode("utf-8")
            if isinstance(x, bytes)
            else str(x)
            for x in np.ravel(raw)
        ]

    else:

        if len(results_matrix.shape) > 1:
            n_cols = results_matrix.shape[1]
        else:
            n_cols = results_matrix.shape[0]

        colnames = [
            f"col_{i}"
            for i in range(n_cols)
        ]


    dt = h5py.string_dtype(
        encoding="utf-8"
    )


    for key in [
        "colnames",
        "column_names",
    ]:

        if key in results_matrix.attrs:
            del results_matrix.attrs[key]


    results_matrix.attrs.create(
        "colnames",
        np.asarray(
            colnames,
            dtype=dt
        )
    )


    results_matrix.attrs.create(
        "column_names",
        np.asarray(
            colnames,
            dtype=dt
        )
    )


    print(
        "    ✓ Patched:",
        results_path
    )

    print(
        "    ✓ Attributes:",
        list(results_matrix.attrs.keys())
    )

    print(
        "    ✓ N column names:",
        len(colnames)
    )

    print(
        "    ✓ First names:",
        colnames[:8]
    )

PY
}


# ============================================================================
# Helper: calculate group N and Cohen-d scale from ACTUAL ROI cohort
# ============================================================================

get_group_scale() {

    local CSV="$1"

    python3 - "$CSV" <<'PY'

import sys
import csv
import math


csv_path = sys.argv[1]

n_tbi = 0
n_ctrl = 0


with open(csv_path, newline="") as f:

    rdr = csv.DictReader(f)

    cols = rdr.fieldnames or []


    if "group" in cols:
        gcol = "group"

    elif "groups" in cols:
        gcol = "groups"

    elif "Group" in cols:
        gcol = "Group"

    elif "GROUP" in cols:
        gcol = "GROUP"

    else:
        print("0 0 0")
        raise SystemExit


    for row in rdr:

        try:

            value = float(row[gcol])

            if value == -1:
                n_tbi += 1

            elif value == 1:
                n_ctrl += 1

        except Exception:
            pass


if n_tbi == 0 or n_ctrl == 0:

    print("0 0 0")

else:

    scale = math.sqrt(
        (n_tbi + n_ctrl) /
        (n_tbi * n_ctrl)
    )

    print(
        n_tbi,
        n_ctrl,
        scale
    )

PY
}


# ============================================================================
# ROI LOOP
# ============================================================================

echo
echo "============================================================"
echo "Starting ROI-wise FA-FWE ModelArray"
echo "============================================================"


shopt -s nullglob


ROI_COUNT=0


for MASK_ABS in "${JHU_VOX_ROOT}"/*_FAtemplate_bin.nii.gz; do

    [[ -f "$MASK_ABS" ]] || continue


    ROI_COUNT=$((ROI_COUNT + 1))


    fname="$(basename "$MASK_ABS")"

    ROI="${fname%_FAtemplate_bin.nii.gz}"


    # Relative to BASE
    MASK_REL="JHU_space/FA_ROIs/nii/${fname}"


    echo
    echo "============================================================"
    echo "ROI ${ROI_COUNT}/${N_MASK}: ${ROI}"
    echo "============================================================"

    echo "Mask absolute:"
    echo "  ${MASK_ABS}"

    echo "Mask relative:"
    echo "  ${MASK_REL}"


    ROI_ROOT="${ROI_ROOT_BASE}/${ROI}"

    mkdir -p "$ROI_ROOT"


    CSV_FAFWE="${ROI_ROOT}/cohort_FA_fwe_${ROI}${OUT_SUFFIX}.csv"

    H5_FAFWE="${ROI_ROOT}/FA_fwe_${ROI}${OUT_SUFFIX}.h5"

    RES_FAFWE="${ROI_ROOT}/FA_fwe_stats_${ROI}${OUT_SUFFIX}"


    # ========================================================================
    # Build FA-FWE cohort CSV
    # ========================================================================

    echo
    echo "  ▶ Building FA-FWE cohort CSV"


    PHENO_CSV_ENV="$PHENO_CSV" \
    FAFWE_NII_DIR_ENV="$FAFWE_NII_DIR" \
    CSV_FAFWE_ENV="$CSV_FAFWE" \
    MASK_REL_ENV="$MASK_REL" \
    python3 - <<'PY'

import os
import csv
import re


pheno_csv = os.environ["PHENO_CSV_ENV"]

img_dir = os.environ["FAFWE_NII_DIR_ENV"]

out_csv = os.environ["CSV_FAFWE_ENV"]

roi_mask_rel = os.environ["MASK_REL_ENV"]


EXCLUDE_IDS = {
    "1158",
}


def normalize_sid(value):

    value = str(value).strip()

    value = re.sub(
        r"\.0$",
        "",
        value
    )

    return value


# --------------------------------------------------------------------------
# Read phenotype/design matrix
# --------------------------------------------------------------------------

with open(pheno_csv, newline="") as f:

    rdr = csv.DictReader(f)

    pheno_rows = list(rdr)

    pheno_cols = rdr.fieldnames or []


# --------------------------------------------------------------------------
# Determine subject ID
# --------------------------------------------------------------------------

def get_sid(row):

    sid = (
        row.get("subject_id")
        or ""
    ).strip()


    if sid:

        return normalize_sid(sid)


    sf = (
        row.get("source_file")
        or ""
    ).strip()


    if sf:

        name = os.path.basename(sf)

        name = re.sub(
            r"\.(mif|nii(\.gz)?)$",
            "",
            name,
            flags=re.I
        )

        return normalize_sid(name)


    return None


# --------------------------------------------------------------------------
# Map phenotype rows by subject ID
# --------------------------------------------------------------------------

pheno_by_id = {}


for row in pheno_rows:

    sid = get_sid(row)

    if sid is None:
        continue

    if sid in EXCLUDE_IDS:
        continue

    pheno_by_id[sid] = row


# --------------------------------------------------------------------------
# Find FA-FWE images
# --------------------------------------------------------------------------

image_ids = set()


if os.path.isdir(img_dir):

    for fn in os.listdir(img_dir):

        if fn.endswith("_FA.nii.gz"):

            sid = fn[:-len("_FA.nii.gz")]

            sid = normalize_sid(sid)

            if sid in EXCLUDE_IDS:
                continue

            image_ids.add(sid)


# --------------------------------------------------------------------------
# Intersection of phenotype subjects and available FA-FWE images
# --------------------------------------------------------------------------

rows = [

    (sid, pheno_by_id[sid])

    for sid in sorted(pheno_by_id.keys())

    if sid in image_ids
]


print(
    "    Subjects in phenotype after exclusions:",
    len(pheno_by_id)
)

print(
    "    FA-FWE images after exclusions:",
    len(image_ids)
)

print(
    "    Subjects entering ModelArray:",
    len(rows)
)


if "1158" in [sid for sid, _ in rows]:

    raise RuntimeError(
        "Subject 1158 unexpectedly survived exclusion."
    )


# --------------------------------------------------------------------------
# Covariate columns
# --------------------------------------------------------------------------

reserved = {
    "scalar_name",
    "source_file",
    "source_mask_file",
    "subject_id",
}


pheno_cov_cols = [

    c for c in pheno_cols

    if c not in reserved
]


if not rows:

    raise RuntimeError(
        "No subjects available for FA-FWE ModelArray."
    )


header = [

    "scalar_name",
    "source_file",
    "source_mask_file",
    "subject_id",

] + pheno_cov_cols


seen = set()

header = [

    h for h in header

    if not (
        h in seen
        or seen.add(h)
    )
]


os.makedirs(
    os.path.dirname(out_csv),
    exist_ok=True
)


# --------------------------------------------------------------------------
# Write cohort CSV
# --------------------------------------------------------------------------

with open(
    out_csv,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=header
    )

    writer.writeheader()


    for sid, row_in in rows:

        row = {
            h: ""
            for h in header
        }


        row["scalar_name"] = "FA_fwe"


        # IMPORTANT:
        # this path is RELATIVE TO BASE
        row["source_file"] = os.path.join(
            "JHU_space",
            "JHU_voxels_FWE",
            "voxel_data_fwe",
            "FA_fwe",
            f"{sid}_FA.nii.gz"
        )


        row["source_mask_file"] = (
            roi_mask_rel
        )


        row["subject_id"] = sid


        for col in pheno_cov_cols:

            if col in row_in:
                row[col] = row_in[col]


        writer.writerow(row)


print(
    "    ✓ Wrote:",
    out_csv
)

PY


    if [[ ! -s "$CSV_FAFWE" ]]; then
        echo "❌ Cohort CSV missing or empty:"
        echo "$CSV_FAFWE"
        exit 1
    fi


    # ========================================================================
    # Actual group counts / Cohen-d scaling for this ROI cohort
    # ========================================================================

    read -r N_TBI N_CTRL SCALE <<< "$(get_group_scale "$CSV_FAFWE")"


    if [[ "$N_TBI" -le 0 || "$N_CTRL" -le 0 ]]; then

        echo "❌ Could not determine TBI/control counts."
        echo "CSV:"
        echo "$CSV_FAFWE"

        exit 1
    fi


    echo
    echo "  • Actual ModelArray cohort:"
    echo "      TBI  (-1) : $N_TBI"
    echo "      CTRL (+1) : $N_CTRL"
    echo "      d scale   : $SCALE"


    # ========================================================================
    # ConVoxel
    # ========================================================================

    mkdir -p "$RES_FAFWE"


    echo
    echo "  ▶ ConVoxel FA_fwe"
    echo "      Output H5: $H5_FAFWE"


    rm -f "$H5_FAFWE"


    convoxel \
        --group-mask-file "$MASK_REL" \
        --cohort-file "$CSV_FAFWE" \
        --relative-root "$BASE" \
        --output-hdf5 "$H5_FAFWE"


    # ========================================================================
    # ModelArray
    # ========================================================================

    echo
    echo "  ▶ ModelArray.lm FA_fwe"


    run_voxel_lm \
        "$H5_FAFWE" \
        "$CSV_FAFWE" \
        "FA_fwe" \
        "$RES_FAFWE"


    # ========================================================================
    # Patch H5
    # ========================================================================

    patch_h5_colnames "$H5_FAFWE"


    # ========================================================================
    # Write voxelwise result maps
    # ========================================================================

    echo
    echo "  ▶ Cleaning previous volumestats maps"


    rm -f \
        "${RES_FAFWE}"/results_lm_*.nii.gz


    echo
    echo "  ▶ volumestats_write FA_fwe"


    volumestats_write \
        --group-mask-file "$MASK_REL" \
        --cohort-file "$CSV_FAFWE" \
        --relative-root "$BASE" \
        --analysis-name results_lm \
        --input-hdf5 "$H5_FAFWE" \
        --output-dir "$RES_FAFWE" \
        --output-ext .nii.gz


    # ========================================================================
    # Cohen's d
    # ========================================================================

    echo
    echo "  ▶ Cohen's d map"


    TMAP="${RES_FAFWE}/results_lm_group.statistic.nii.gz"


    if [[ ! -f "$TMAP" ]]; then

        TMAP=$(
            find "$RES_FAFWE" \
                -maxdepth 1 \
                -type f \
                -name 'results_lm_*group*.statistic.nii.gz' \
                | head -n 1
        )

    fi


    if [[ -z "${TMAP:-}" || ! -f "$TMAP" ]]; then

        echo "    ⚠️ No group t-map found."
        echo "    Skipping Cohen's d for ${ROI}."

    else

        echo "    • t-map:"
        echo "      $(basename "$TMAP")"


        D_MAP="${RES_FAFWE}/results_lm_group${OUT_SUFFIX}.d.nii.gz"

        AD_MAP="${RES_FAFWE}/results_lm_group${OUT_SUFFIX}.absd.nii.gz"


        mrcalc \
            "$TMAP" \
            "$SCALE" \
            -mult \
            "$D_MAP" \
            -force


        mrcalc \
            "$D_MAP" \
            -abs \
            "$AD_MAP" \
            -force


        echo "    ✓ Cohen d:"
        echo "      $D_MAP"

        echo "    ✓ |Cohen d|:"
        echo "      $AD_MAP"

    fi


    echo
    echo "  ✅ Finished ${ROI}"

done


shopt -u nullglob


# ============================================================================
# FINAL CHECK
# ============================================================================

echo
echo "============================================================"
echo "FINAL SUMMARY"
echo "============================================================"


N_ROI_DIRS=$(
    find "$ROI_ROOT_BASE" \
        -mindepth 1 \
        -maxdepth 1 \
        -type d \
        | wc -l
)


N_STATS=$(
    find "$ROI_ROOT_BASE" \
        -mindepth 2 \
        -maxdepth 2 \
        -type d \
        -name 'FA_fwe_stats_*_MRupdate' \
        | wc -l
)


N_DMAPS=$(
    find "$ROI_ROOT_BASE" \
        -type f \
        -name 'results_lm_group_MRupdate.d.nii.gz' \
        | wc -l
)


N_ABSDMAPS=$(
    find "$ROI_ROOT_BASE" \
        -type f \
        -name 'results_lm_group_MRupdate.absd.nii.gz' \
        | wc -l
)


echo "ROI directories      : $N_ROI_DIRS"
echo "FA-FWE stats dirs    : $N_STATS"
echo "Cohen-d maps         : $N_DMAPS"
echo "|Cohen-d| maps       : $N_ABSDMAPS"

echo
echo "Output root:"
echo "$ROI_ROOT_BASE"

echo
echo "🎉 00-admission FA-FWE ModelArray completed."
echo
