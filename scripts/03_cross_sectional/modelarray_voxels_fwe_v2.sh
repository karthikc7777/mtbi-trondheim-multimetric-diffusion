#!/usr/bin/env bash
set -euo pipefail

# ============================
#  ROI-wise voxel ModelArray
#  FA_fwe + MD_fwe, JHU ROI masks in FA-template space
#  MR_update-adjusted, CSD3 patched version
# ============================

# --- CSD3 / HPC setup -------------------------------------------------------

CONDA_SH="${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "❌ Cannot find conda.sh at: $CONDA_SH"
  echo "   Edit CONDA_SH near the top of this script to point to your Miniforge install."
  exit 1
fi

module load mrtrix || {
  echo "❌ Could not load MRtrix module"
  exit 1
}

set +u
source "$CONDA_SH"
conda activate modelarray || {
  echo "❌ Could not activate 'modelarray' env"
  exit 1
}
set -u

cleanup_conda() {
  set +u
  conda deactivate >/dev/null 2>&1 || true
  set -u
}
trap cleanup_conda EXIT


# --- Environment checks -----------------------------------------------------

echo "=== Environment checks ==="

which convoxel          || { echo "❌ convoxel not found. Install ModelArrayIO in the modelarray env."; exit 1; }
which volumestats_write || { echo "❌ volumestats_write not found. Install ModelArrayIO in the modelarray env."; exit 1; }
which Rscript           || { echo "❌ Rscript not found in modelarray env."; exit 1; }
which mrconvert         || { echo "❌ mrconvert not found after module load mrtrix."; exit 1; }
which mrcalc            || { echo "❌ mrcalc not found after module load mrtrix."; exit 1; }

mrconvert -version

Rscript -e "library(ModelArray); cat('ModelArray version:', as.character(packageVersion('ModelArray')), '\n')"

python3 - <<'PYCHK'
import numpy, h5py
print("Python packages OK: numpy, h5py")
PYCHK

echo "=========================="


# ---- CONFIG: EDIT THESE IF NEEDED -----------------------------------------

TEMPLATE_ROOT="/path/to/mTBI_Trondheim"

TP="12-months"
#TP="03-months"
#TP="00-admission"

BASE="${TEMPLATE_ROOT}/${TP}/template_space/fod_template"

# FWE whole-brain images (NIfTI)
# Expected filenames:
#   <sid>_FA.nii.gz
#   <sid>_MD.nii.gz
FAFWE_NII_DIR="${BASE}/voxel_data_fwe/FA_fwe"
MDFWE_NII_DIR="${BASE}/voxel_data_fwe/MD_fwe"

# JHU ROI voxel masks in FA-template space
JHU_VOX_ROOT="${BASE}/JHU_space/FA_ROIs/nii"

# Design matrix with MR_update
# IMPORTANT: make sure this matches TP and contains MR_update
PHENO_CSV="${BASE}/design_matrix_12months_modelarray_exluded_FA_v2.csv"

# Examples:
# PHENO_CSV="${BASE}/design_matrix_00admission_modelarray_exluded_FA_with_MR_update_no1158.csv"
# PHENO_CSV="${BASE}/design_matrix_03months_modelarray_exluded_FA_with_MR_update.csv"
# PHENO_CSV="${BASE}/design_matrix_12months_modelarray_exluded_FA_with_MR_update.csv"

OUT_SUFFIX="_MRupdate"
ROI_ROOT_BASE="${BASE}/voxel_data_roi_fwe${OUT_SUFFIX}"

mkdir -p "$ROI_ROOT_BASE"

[[ -d "$BASE" ]] || { echo "❌ BASE not found: $BASE"; exit 1; }
[[ -f "$PHENO_CSV" ]] || { echo "❌ PHENO_CSV not found: $PHENO_CSV"; exit 1; }
[[ -d "$FAFWE_NII_DIR" ]] || { echo "❌ FAFWE_NII_DIR not found: $FAFWE_NII_DIR"; exit 1; }
[[ -d "$MDFWE_NII_DIR" ]] || { echo "❌ MDFWE_NII_DIR not found: $MDFWE_NII_DIR"; exit 1; }
[[ -d "$JHU_VOX_ROOT" ]] || { echo "❌ JHU_VOX_ROOT not found: $JHU_VOX_ROOT"; exit 1; }


# ---- Check design matrix ---------------------------------------------------

echo "=== Checking design matrix ==="

python3 - "$PHENO_CSV" <<'PY'
import sys
import pandas as pd

csv_path = sys.argv[1]
df = pd.read_csv(csv_path)

print("CSV:", csv_path)
print("Rows:", len(df))
print("Columns:", list(df.columns))

gcols = [c for c in ["group", "groups", "Group", "GROUP"] if c in df.columns]
if not gcols:
    raise SystemExit("❌ Could not find group/groups column.")

mr_cols = [c for c in ["MR_update", "mr_update", "MRI_update", "MRupdate", "mri_update"] if c in df.columns]
if not mr_cols:
    raise SystemExit("❌ Could not find MR_update column.")

mr = pd.to_numeric(df[mr_cols[0]], errors="coerce")
if mr.isna().any():
    print(df.loc[mr.isna()].head())
    raise SystemExit("❌ MR_update contains NA/non-numeric values.")

print("Group counts:")
print(df[gcols[0]].value_counts(dropna=False).sort_index())

print("MR_update counts:")
print(mr.value_counts(dropna=False).sort_index())

print("✓ Design matrix looks OK.")
PY

echo "=============================="


# ---- Compute N1, N2, SCALE for Cohen's d ----------------------------------

read -r N1 N2 SCALE <<EOF
$(python3 - "$PHENO_CSV" <<'PY'
import sys, csv, math

p = sys.argv[1]
n1 = n2 = 0

with open(p, newline='') as f:
    rdr = csv.DictReader(f)
    cols = rdr.fieldnames or []
    gcol = 'group' if 'group' in cols else ('groups' if 'groups' in cols else None)

    if gcol is None:
        print("0 0 0")
        sys.exit(0)

    for r in rdr:
        try:
            v = float(r[gcol])
            if v == -1:
                n1 += 1
            elif v == 1:
                n2 += 1
        except Exception:
            pass

if n1 == 0 or n2 == 0:
    print("0 0 0")
else:
    print(n1, n2, math.sqrt((n1 + n2) / (n1 * n2)))
PY
)
EOF

[[ "$N1" -gt 0 && "$N2" -gt 0 ]] || {
  echo "❌ Could not detect groups -1/+1 in ${PHENO_CSV}"
  exit 1
}

echo "✔ group counts: N_TBI=${N1}, N_CTRL=${N2}, scale=${SCALE}"


# ---- Helper: ModelArray.lm -------------------------------------------------

run_voxel_lm () {
  local H5="$1"
  local CSV_ROI="$2"
  local METRIC="$3"
  local OUTDIR="$4"

  H5_PATH="$H5" CSV_PATH="$CSV_ROI" METRIC="$METRIC" OUTDIR="$OUTDIR" Rscript --vanilla - <<'EOF'
suppressPackageStartupMessages({
  library(ModelArray)
  if (!requireNamespace("rhdf5", quietly=TRUE)) stop("Need 'rhdf5'")
  library(rhdf5)
})

h5      <- Sys.getenv("H5_PATH")
csv     <- Sys.getenv("CSV_PATH")
metric  <- Sys.getenv("METRIC")
outdir  <- Sys.getenv("OUTDIR")

ph <- read.csv(csv, check.names = FALSE)
nms <- names(ph)

grp_col <- c("group","groups","Group","GROUP")
grp_col <- grp_col[grp_col %in% nms]
stopifnot(length(grp_col) >= 1)

if (!"group" %in% nms) {
  ph[["group"]] <- ph[[grp_col[1]]]
}

ph[["group"]] <- as.numeric(ph[["group"]])

if (!"sex" %in% nms && "sex_binary" %in% nms) {
  ph[["sex"]] <- ph[["sex_binary"]]
}

if (!"sex" %in% names(ph)) {
  stop("Could not find sex or sex_binary column.")
}

mr_col <- c("MR_update", "mr_update", "MRI_update", "MRupdate", "mri_update")
mr_col <- mr_col[mr_col %in% names(ph)]

if (length(mr_col) < 1) {
  stop("MR_update column not found in cohort/design CSV.")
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
  paste(names(table(ph[["MR_update"]])), as.integer(table(ph[["MR_update"]])), sep="=", collapse=", ")
)

use_age2   <- all(c("age","age2") %in% names(ph))
use_age_z2 <- all(c("age_z","age2_z") %in% names(ph))

fm <- NULL

if (use_age2) {
  fm <- as.formula(paste0(metric, " ~ group + age + age2 + sex + MR_update"))
  message("  • Using formula: ", deparse(fm))
}

if (is.null(fm) && use_age_z2) {
  fm <- as.formula(paste0(metric, " ~ group + age_z + age2_z + sex + MR_update"))
  message("  • Using formula: ", deparse(fm))
}

if (is.null(fm)) {
  stop("Could not find expected age/age2 or age_z/age2_z columns.")
}

scalars <- tryCatch(ModelArray::availableScalarTypes(h5), error=function(e) character())

if (!length(scalars)) {
  ls <- rhdf5::h5ls(h5)
  scalars <- unique(ls$name[ls$group == "/scalars"])
}

stopifnot(length(scalars) > 0)

pick <- NULL

if (metric %in% scalars) {
  pick <- metric
}

if (is.null(pick)) {
  cand <- scalars[grep(metric, scalars, ignore.case = TRUE)]
  if (length(cand)) pick <- cand[[1]]
}

if (is.null(pick)) {
  pick <- scalars[[1]]
}

message("  • Using scalar type: ", pick)

ma <- ModelArray(h5, scalar_types = pick)

lm_formals <- names(formals(ModelArray::ModelArray.lm))

args <- list(formula = fm, scalar = pick)

if ("data" %in% lm_formals) {
  args[["data"]] <- ma
} else if ("object" %in% lm_formals) {
  args[["object"]] <- ma
} else {
  stop("ModelArray.lm expects 'data' or 'object'")
}

if ("phenotypes" %in% lm_formals) {
  args[["phenotypes"]] <- ph
} else if ("ph" %in% lm_formals) {
  args[["ph"]] <- ph
} else {
  args[["phenotypes"]] <- ph
}

if ("n_cores" %in% lm_formals) args[["n_cores"]] <- 1
if ("cores"   %in% lm_formals) args[["cores"]]   <- 1

res_df <- do.call(ModelArray::ModelArray.lm, args)

dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

writeResults(
  h5,
  df.output = res_df,
  analysis_name = "results_lm"
)
EOF
}


# ---- Helper: patch HDF5 result metadata for volumestats_write --------------

patch_h5_colnames () {
  local H5="$1"

  echo "  ▶ Patching HDF5 result metadata: ${H5}"

  H5_PATH="$H5" python3 - <<'PY'
import os
import h5py
import numpy as np

h5_path = os.environ["H5_PATH"]

with h5py.File(h5_path, "r+") as h5:
    results_path = "/results/results_lm/results_matrix"
    colnames_path = "/results/results_lm/column_names"

    if results_path not in h5:
        print("Available HDF5 items:")
        def visitor(name, obj):
            print(name)
        h5.visititems(visitor)
        raise RuntimeError(f"Could not find {results_path}")

    results_matrix = h5[results_path]

    if colnames_path in h5:
        raw = h5[colnames_path][()]
        colnames = [
            x.decode("utf-8") if isinstance(x, bytes) else str(x)
            for x in np.ravel(raw)
        ]
    else:
        n_cols = results_matrix.shape[1] if len(results_matrix.shape) > 1 else results_matrix.shape[0]
        colnames = [f"col_{i}" for i in range(n_cols)]

    dt = h5py.string_dtype(encoding="utf-8")

    for key in ["colnames", "column_names"]:
        if key in results_matrix.attrs:
            del results_matrix.attrs[key]

    results_matrix.attrs.create("colnames", np.asarray(colnames, dtype=dt))
    results_matrix.attrs.create("column_names", np.asarray(colnames, dtype=dt))

    print("    ✓ Patched:", results_path)
    print("    ✓ Attributes now:", list(results_matrix.attrs.keys()))
    print("    ✓ Number of column names:", len(colnames))
    print("    ✓ First few column names:", colnames[:8])
PY
}


# ---- ROI loop ---------------------------------------------------------------

echo "=== ROI-wise voxel ModelArray for FA_fwe + MD_fwe, adjusted for MR_update ==="

shopt -s nullglob

for MASK_ABS in "${JHU_VOX_ROOT}"/*_FAtemplate_bin.nii.gz; do
  [[ -f "$MASK_ABS" ]] || continue

  fname="$(basename "$MASK_ABS")"
  ROI="${fname%_FAtemplate_bin.nii.gz}"
  MASK_REL="JHU_space/FA_ROIs/nii/${fname}"

  echo
  echo "==== ROI: ${ROI} ===="
  echo "  Mask abs: ${MASK_ABS}"
  echo "  Mask rel: ${MASK_REL}"

  ROI_ROOT="${ROI_ROOT_BASE}/${ROI}"
  mkdir -p "$ROI_ROOT"

  CSV_FAFWE="${ROI_ROOT}/cohort_FA_fwe_${ROI}${OUT_SUFFIX}.csv"
  CSV_MDFWE="${ROI_ROOT}/cohort_MD_fwe_${ROI}${OUT_SUFFIX}.csv"

  echo "  ▶ Building ROI cohort CSV FA_fwe"

  python3 - <<PY
import os, csv, re

pheno_csv    = r"${PHENO_CSV}"
img_dir      = r"${FAFWE_NII_DIR}"
out_csv      = r"${CSV_FAFWE}"
roi_mask_rel = r"${MASK_REL}"

with open(pheno_csv, newline="") as f:
    rdr = csv.DictReader(f)
    pheno_rows = list(rdr)
    pheno_cols = rdr.fieldnames or []

def get_sid(row):
    sid = (row.get("subject_id") or "").strip()
    if sid:
        return sid

    sf = (row.get("source_file") or "").strip()
    if sf:
        name = os.path.basename(sf)
        name = re.sub(r'\.(mif|nii(\.gz)?)$', '', name, flags=re.I)
        return name

    return None

pheno_by_id = {}
for r in pheno_rows:
    sid = get_sid(r)
    if sid:
        pheno_by_id[sid] = r

ids = set()
if os.path.isdir(img_dir):
    for fn in os.listdir(img_dir):
        if fn.endswith("_FA.nii.gz"):
            ids.add(fn[:-len("_FA.nii.gz")])

rows = [(sid, pheno_by_id[sid]) for sid in sorted(pheno_by_id.keys()) if sid in ids]

reserved = {"scalar_name", "source_file", "source_mask_file", "subject_id"}
pheno_cov_cols = [c for c in pheno_cols if c not in reserved]

if not rows:
    print("   ⚠️ No rows for FA_fwe")
else:
    header = ["scalar_name", "source_file", "source_mask_file", "subject_id"] + pheno_cov_cols
    seen = set()
    header = [h for h in header if not (h in seen or seen.add(h))]

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()

        for sid, r in rows:
            row = {h: "" for h in header}
            row["scalar_name"] = "FA_fwe"
            row["source_file"] = os.path.join("voxel_data_fwe", "FA_fwe", f"{sid}_FA.nii.gz")
            row["source_mask_file"] = roi_mask_rel
            row["subject_id"] = sid

            for c in pheno_cov_cols:
                if c in r:
                    row[c] = r[c]

            w.writerow(row)

print("   CSV_FA_fwe:", out_csv)
PY

  echo "  ▶ Building ROI cohort CSV MD_fwe"

  python3 - <<PY
import os, csv, re

pheno_csv    = r"${PHENO_CSV}"
img_dir      = r"${MDFWE_NII_DIR}"
out_csv      = r"${CSV_MDFWE}"
roi_mask_rel = r"${MASK_REL}"

with open(pheno_csv, newline="") as f:
    rdr = csv.DictReader(f)
    pheno_rows = list(rdr)
    pheno_cols = rdr.fieldnames or []

def get_sid(row):
    sid = (row.get("subject_id") or "").strip()
    if sid:
        return sid

    sf = (row.get("source_file") or "").strip()
    if sf:
        name = os.path.basename(sf)
        name = re.sub(r'\.(mif|nii(\.gz)?)$', '', name, flags=re.I)
        return name

    return None

pheno_by_id = {}
for r in pheno_rows:
    sid = get_sid(r)
    if sid:
        pheno_by_id[sid] = r

ids = set()
if os.path.isdir(img_dir):
    for fn in os.listdir(img_dir):
        if fn.endswith("_MD.nii.gz"):
            ids.add(fn[:-len("_MD.nii.gz")])

rows = [(sid, pheno_by_id[sid]) for sid in sorted(pheno_by_id.keys()) if sid in ids]

reserved = {"scalar_name", "source_file", "source_mask_file", "subject_id"}
pheno_cov_cols = [c for c in pheno_cols if c not in reserved]

if not rows:
    print("   ⚠️ No rows for MD_fwe")
else:
    header = ["scalar_name", "source_file", "source_mask_file", "subject_id"] + pheno_cov_cols
    seen = set()
    header = [h for h in header if not (h in seen or seen.add(h))]

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()

        for sid, r in rows:
            row = {h: "" for h in header}
            row["scalar_name"] = "MD_fwe"
            row["source_file"] = os.path.join("voxel_data_fwe", "MD_fwe", f"{sid}_MD.nii.gz")
            row["source_mask_file"] = roi_mask_rel
            row["subject_id"] = sid

            for c in pheno_cov_cols:
                if c in r:
                    row[c] = r[c]

            w.writerow(row)

print("   CSV_MD_fwe:", out_csv)
PY

  for METRIC in FA_fwe MD_fwe; do
    if [[ "$METRIC" == "FA_fwe" ]]; then
      CSV_THIS="$CSV_FAFWE"
      H5_THIS="${ROI_ROOT}/FA_fwe_${ROI}${OUT_SUFFIX}.h5"
      RES_THIS="${ROI_ROOT}/FA_fwe_stats_${ROI}${OUT_SUFFIX}"
    else
      CSV_THIS="$CSV_MDFWE"
      H5_THIS="${ROI_ROOT}/MD_fwe_${ROI}${OUT_SUFFIX}.h5"
      RES_THIS="${ROI_ROOT}/MD_fwe_stats_${ROI}${OUT_SUFFIX}"
    fi

    if [[ ! -s "$CSV_THIS" ]]; then
      echo "  ⚠️ Cohort CSV missing/empty for ${METRIC} — skipping ${ROI} ${METRIC}"
      continue
    fi

    mkdir -p "$RES_THIS"

    echo "  ▶ ConVoxel ${METRIC} → ${H5_THIS}"
    rm -f "$H5_THIS"

    convoxel \
      --group-mask-file "$MASK_REL" \
      --cohort-file "$CSV_THIS" \
      --relative-root "$BASE" \
      --output-hdf5 "$H5_THIS"

    echo "  ▶ ModelArray.lm ${METRIC}"
    run_voxel_lm "$H5_THIS" "$CSV_THIS" "$METRIC" "$RES_THIS"

    patch_h5_colnames "$H5_THIS"

    echo "  ▶ Cleaning old volumestats outputs"
    rm -f "${RES_THIS}"/results_lm_*.nii.gz

    echo "  ▶ volumestats_write ${METRIC}"

    volumestats_write \
      --group-mask-file "$MASK_REL" \
      --cohort-file "$CSV_THIS" \
      --relative-root "$BASE" \
      --analysis-name results_lm \
      --input-hdf5 "$H5_THIS" \
      --output-dir "$RES_THIS" \
      --output-ext .nii.gz

    echo "  ▶ Cohen's d map ${METRIC}"

    TMAP="${RES_THIS}/results_lm_group.statistic.nii.gz"

    if [[ ! -f "$TMAP" ]]; then
      TMAP=$(ls "${RES_THIS}"/results_lm_*group*.statistic.nii.gz 2>/dev/null | head -n 1 || true)
    fi

    if [[ -z "${TMAP}" || ! -f "$TMAP" ]]; then
      echo "    ℹ️ No t-map found for ${METRIC} in ${RES_THIS} — skipping d."
    else
      echo "    • Using t-map $(basename "$TMAP")"

      D_MAP="${RES_THIS}/results_lm_group${OUT_SUFFIX}.d.nii.gz"
      AD_MAP="${RES_THIS}/results_lm_group${OUT_SUFFIX}.absd.nii.gz"

      mrcalc "$TMAP" "$SCALE" -mult "$D_MAP" -force
      mrcalc "$D_MAP" -abs "$AD_MAP" -force
    fi
  done

  echo "  ✅ Finished ROI ${ROI}"
done

shopt -u nullglob

echo
echo "🎉 Done."
echo "  Per-ROI outputs under: ${ROI_ROOT_BASE}/<ROI>/FA_fwe_stats_<ROI>${OUT_SUFFIX}/ and MD_fwe_stats_<ROI>${OUT_SUFFIX}/"
echo "  FA_fwe dir: ${FAFWE_NII_DIR} expects <sid>_FA.nii.gz"
echo "  MD_fwe dir: ${MDFWE_NII_DIR} expects <sid>_MD.nii.gz"
