#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# ModelArray fixel-wise FD analysis with MR_update covariate
# CSD3/HPC patched version
#
# Uses:
#   - local Miniforge conda env: modelarray
#   - HPC MRtrix module
#   - ModelArrayIO tools: confixel, fixelstats_write
#   - R ModelArray package
#
# Model:
#   FD ~ group + age_z + age2_z + sex + MR_update
# or:
#   FD ~ group + age + I(age_squared_orth) + sex + MR_update
#
# Outputs are suffixed with:
#   _MRupdate
# ============================================================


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
  echo "❌ Could not activate 'modelarray'"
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

which confixel         || { echo "❌ confixel not found. Install ModelArrayIO in the modelarray env."; exit 1; }
which fixelstats_write || { echo "❌ fixelstats_write not found. Install ModelArrayIO in the modelarray env."; exit 1; }
which Rscript          || { echo "❌ Rscript not found in modelarray env."; exit 1; }
which mrconvert        || { echo "❌ mrconvert not found after module load mrtrix."; exit 1; }
which mrcalc           || { echo "❌ mrcalc not found after module load mrtrix."; exit 1; }
which fixel2voxel      || { echo "❌ fixel2voxel not found after module load mrtrix."; exit 1; }

mrconvert --version

Rscript -e "library(ModelArray); cat('ModelArray version:', as.character(packageVersion('ModelArray')), '\n')"

python3 - <<'PY'
import numpy, nibabel, matplotlib, h5py
print("Python packages OK: numpy, nibabel, matplotlib, h5py")
PY

echo "=========================="


# --- Patch ModelArrayIO fixel scalar issue ----------------------------------
# Fixes:
# TypeError: only 0-dimensional arrays can be converted to Python scalars

echo "=== Checking ModelArrayIO fixel scalar patch ==="

python3 - <<'PY'
import os
import re
import inspect
import modelarrayio.utils.fixels as fx

path = inspect.getsourcefile(fx)
print("ModelArrayIO fixels.py:", path)

with open(path, "r") as f:
    txt = f.read()

if "np.asarray" in txt and "max_fixel_id" in txt:
    print("ModelArrayIO fixels.py already appears patched or compatible.")
else:
    if "import numpy as np" not in txt:
        lines = txt.splitlines()
        inserted = False
        for i, line in enumerate(lines):
            if line.startswith("import ") or line.startswith("from "):
                lines.insert(i, "import numpy as np")
                inserted = True
                break
        if not inserted:
            lines.insert(0, "import numpy as np")
        txt = "\n".join(lines) + "\n"

    pattern = r"max_fixel_id\s*=\s*max_id\s*\+\s*int\((.*?)\)"
    replacement = r"max_fixel_id = max_id + int(np.asarray(\1).max())"

    new_txt, n = re.subn(pattern, replacement, txt, count=1, flags=re.DOTALL)

    if n == 0:
        print("⚠️ Could not automatically patch fixels.py.")
        print("   If confixel fails, inspect with:")
        print(f"   nl -ba {path} | sed -n '110,135p'")
    else:
        backup = path + ".bak_before_scalar_patch"
        if not os.path.exists(backup):
            with open(backup, "w") as f:
                f.write(txt)
        with open(path, "w") as f:
            f.write(new_txt)
        print("✓ Patched ModelArrayIO fixels.py")
        print("  Backup:", backup)
PY

echo "================================================"


# --- Patch ModelArrayIO h5_to_fixels colnames issue -------------------------
# This lets fixelstats_write accept either colnames or column_names if present.
# The actual HDF5 attributes are added later using h5py after writeResults().

echo "=== Checking ModelArrayIO h5_to_fixels colnames patch ==="

python3 - <<'PY'
import os
import inspect
import modelarrayio.cli.h5_to_fixels as h5fix

path = inspect.getsourcefile(h5fix)
print("ModelArrayIO h5_to_fixels.py:", path)

with open(path, "r") as f:
    txt = f.read()

backup = path + ".bak_before_colnames_patch"

if "attrs.get('colnames'" in txt and "attrs.get('column_names'" in txt:
    print("h5_to_fixels.py already appears patched.")
else:
    old = "names_data = results_matrix.attrs['colnames']"

    new = """names_data = results_matrix.attrs.get('colnames', None)
    if names_data is None:
        names_data = results_matrix.attrs.get('column_names', None)
    if names_data is None:
        raise KeyError("Could not find 'colnames' or 'column_names' attribute in results_matrix. Available attributes: " + str(list(results_matrix.attrs.keys())))"""

    if old not in txt:
        print("⚠️ Exact old line not found. Relevant lines:")
        for i, line in enumerate(txt.splitlines(), start=1):
            if "colnames" in line or "column_names" in line or "results_matrix.attrs" in line:
                print(f"{i}: {line}")
    else:
        if not os.path.exists(backup):
            with open(backup, "w") as f:
                f.write(txt)
        txt = txt.replace(old, new)
        with open(path, "w") as f:
            f.write(txt)
        print("✓ Patched h5_to_fixels.py")
        print("  Backup:", backup)
PY

echo "=========================================================="


# ── Paths: EDIT HERE if needed ──────────────────────────────────────────────

TEMPLATE_ROOT="/path/to/mTBI_Trondheim"

#TP="00-admission"
#TP="03-months"
 TP="12-months"

BASE_DIR="${TEMPLATE_ROOT}/${TP}/template_space/fod_template"

# IMPORTANT:
# This CSV must contain MR_update and should not contain unmatched rows.
# If this v2 file is not the MR-update version, change to the *_with_MR_update_no1158.csv file.
CSV_PATH="${BASE_DIR}/design_matrix_12months_modelarray_excluded_FD_v2.csv"

# Examples:
# CSV_PATH="${BASE_DIR}/design_matrix_00admission_modelarray_excluded_FD_with_MR_update_no1158.csv"
# CSV_PATH="${BASE_DIR}/design_matrix_03months_modelarray_excluded_FD_with_MR_update.csv"
# CSV_PATH="${BASE_DIR}/design_matrix_12months_modelarray_excluded_FD_with_MR_update.csv"

JHU_ROOT="${BASE_DIR}/JHU_space/JHU_fixels_raw_FAreg"

[[ -d "$BASE_DIR" ]] || { echo "❌ BASE_DIR not found: $BASE_DIR"; exit 1; }
[[ -f "$CSV_PATH" ]] || { echo "❌ CSV_PATH not found: $CSV_PATH"; exit 1; }
[[ -d "$JHU_ROOT" ]] || { echo "❌ JHU_ROOT not found: $JHU_ROOT"; exit 1; }

OUT_SUFFIX="_MRupdate"
GLOBAL_SUMMARY_CSV="${BASE_DIR}/JHU_space/group_effect_summary_all_rois_FAreg${OUT_SUFFIX}.csv"


# ── Check CSV columns before running ────────────────────────────────────────

echo "=== Checking design matrix ==="

python3 - "$CSV_PATH" <<'PY'
import sys
import pandas as pd

csv_path = sys.argv[1]
df = pd.read_csv(csv_path)

print("CSV:", csv_path)
print("Rows:", len(df))
print("Columns:", list(df.columns))

group_cols = [c for c in ["groups", "group", "Group", "GROUP"] if c in df.columns]
if not group_cols:
    raise SystemExit("❌ Could not find group/groups column.")

mr_cols = [c for c in ["MR_update", "mr_update", "MRI_update", "MRupdate", "mri_update"] if c in df.columns]
if not mr_cols:
    raise SystemExit("❌ Could not find MR_update column. Use the *_with_MR_update*.csv design matrix.")

mr = pd.to_numeric(df[mr_cols[0]], errors="coerce")
if mr.isna().any():
    bad = df.loc[mr.isna()]
    print(bad.head())
    raise SystemExit("❌ MR_update contains NA/non-numeric values.")

print("Group counts:")
print(df[group_cols[0]].value_counts(dropna=False).sort_index())

print("MR_update counts:")
print(mr.value_counts(dropna=False).sort_index())

print("✓ Design matrix looks OK.")
PY

echo "=============================="


# ── Helper: print header once for global CSV ────────────────────────────────

init_global_csv () {
  local csv="$1"
  if [[ ! -s "$csv" ]]; then
    printf "roi,n_vox,median_|d|,p75_|d|,p90_|d|,p95_|d|,max_|d|,mean_signed_d,vox_|d|>0.10,vox_|d|>0.20,vox_|d|>0.30\n" > "$csv"
  fi
}


# ── Helper: per-ROI summaries + masks ──────────────────────────────────────

summarize_group_effect () {
  local ROI_NAME="$1"
  local RES_DIR="$2"
  local GLOBAL_CSV="$3"
  local SUF="${OUT_SUFFIX}"

  local D="${RES_DIR}/results_lm_group${SUF}.d.mif"
  local AD="${RES_DIR}/results_lm_group${SUF}.absd.mif"

  [[ -f "$D" && -f "$AD" ]] || {
    echo "   ⚠️ No group d/absd maps in $RES_DIR"
    return 0
  }

  echo "   ▶ Summaries & masks for ${ROI_NAME} (group)"

  fixel2voxel "$AD" max  "${RES_DIR}/absd_vox_max${SUF}.mif" -force
  fixel2voxel "$D"  mean "${RES_DIR}/d_vox_mean${SUF}.mif"   -force

  mrconvert "${RES_DIR}/absd_vox_max${SUF}.mif" "${RES_DIR}/absd_vox_max${SUF}.nii.gz" -force
  mrconvert "${RES_DIR}/d_vox_mean${SUF}.mif"   "${RES_DIR}/d_vox_mean${SUF}.nii.gz"   -force

  ROI_NAME="$ROI_NAME" RESULTS_DIR="$RES_DIR" GLOBAL_CSV="$GLOBAL_CSV" OUT_SUFFIX="$SUF" python3 - <<'PY'
import os
import json
import numpy as np
import nibabel as nib

res = os.environ["RESULTS_DIR"]
roi = os.environ["ROI_NAME"]
gcsv = os.environ["GLOBAL_CSV"]
suf = os.environ.get("OUT_SUFFIX", "")

absd_path = os.path.join(res, f"absd_vox_max{suf}.nii.gz")
dmean_path = os.path.join(res, f"d_vox_mean{suf}.nii.gz")

absd = nib.load(absd_path).get_fdata().ravel()
dmean_img = nib.load(dmean_path).get_fdata()

absd = absd[np.isfinite(absd) & (absd > 0)]

p = lambda q: float(np.percentile(absd, q)) if absd.size else float("nan")
dmean = float(np.nanmean(dmean_img)) if np.isfinite(dmean_img).any() else float("nan")

summary = {
    "roi": roi,
    "n_vox": int(absd.size),
    "median_|d|": p(50),
    "p75_|d|": p(75),
    "p90_|d|": p(90),
    "p95_|d|": p(95),
    "max_|d|": float(absd.max()) if absd.size else float("nan"),
    "mean_signed_d": dmean,
    "vox_|d|>0.10": int((absd > 0.10).sum()),
    "vox_|d|>0.20": int((absd > 0.20).sum()),
    "vox_|d|>0.30": int((absd > 0.30).sum()),
}

json_path = os.path.join(res, f"group_effect_summary{suf}.json")
with open(json_path, "w") as f:
    json.dump(summary, f, indent=2)

hdr = [
    "roi", "n_vox", "median_|d|", "p75_|d|", "p90_|d|",
    "p95_|d|", "max_|d|", "mean_signed_d",
    "vox_|d|>0.10", "vox_|d|>0.20", "vox_|d|>0.30"
]
row = [str(summary[k]) for k in hdr]

with open(gcsv, "a") as f:
    f.write(",".join(row) + "\n")

print("   ✓ JSON:", json_path)
print("   ✓ Appended to:", gcsv)
PY

  for TH in 0.10 0.20 0.30; do
    tag="$(printf '%s' "$TH" | sed 's/^0\.//; s/\.//g')"
    OUT_FIX="${RES_DIR}/group_absd_gt${tag}${SUF}.mif"
    OUT_VOX="${RES_DIR}/group_absd_gt${tag}${SUF}_vox.mif"

    mrcalc "$D" -abs "$TH" -gt "$OUT_FIX" -force
    fixel2voxel "$OUT_FIX" max "$OUT_VOX" -force
    mrconvert "$OUT_VOX" "${RES_DIR}/group_absd_gt${tag}${SUF}_vox.nii.gz" -force
  done

  echo "   ✓ Wrote masks: group_absd_gt10/20/30${SUF} (.mif + _vox.nii.gz)"
}


# ── Pre-compute N1/N2/scale from CSV once ───────────────────────────────────

read -r N1 N2 SCALE <<EOF
$(python3 - "$CSV_PATH" <<'PY'
import sys
import csv
import math

p = sys.argv[1]
n1 = 0
n2 = 0

with open(p, newline="") as f:
    rdr = csv.DictReader(f)
    fieldnames = rdr.fieldnames or []

    gcol = None
    for cand in ["groups", "group", "Group", "GROUP"]:
        if cand in fieldnames:
            gcol = cand
            break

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
  echo "❌ Could not detect groups -1/+1 in ${CSV_PATH}"
  exit 1
}

echo "✔ group counts: N_TBI=${N1}, N_CTRL=${N2}, scale=${SCALE}"

init_global_csv "$GLOBAL_SUMMARY_CSV"


# ── Iterate over all ROIs under JHU_ROOT ────────────────────────────────────

shopt -s nullglob

ROI_DIRS=("${JHU_ROOT}"/*)
[[ ${#ROI_DIRS[@]} -gt 0 ]] || {
  echo "❌ No ROI folders found under: ${JHU_ROOT}"
  exit 1
}

for ROI_DIR in "${ROI_DIRS[@]}"; do
  [[ -d "$ROI_DIR" ]] || continue

  ROI_NAME="$(basename "$ROI_DIR")"

  FD_SUBDIR="${ROI_DIR}/fd_sm_sifted"
  INDEX_FILE="${FD_SUBDIR}/index.mif"
  DIRECTIONS_FILE="${FD_SUBDIR}/directions.mif"

  H5_PATH="${ROI_DIR}/FD_${ROI_NAME}_sm${OUT_SUFFIX}.h5"
  RESULTS_DIR="${ROI_DIR}/results_lm_fd_sm_sifted${OUT_SUFFIX}"

  echo
  echo "==== Processing ROI: ${ROI_NAME} (FD_sm) ===="
  echo "  FD dir : ${FD_SUBDIR}"
  echo "  CSV    : ${CSV_PATH}"
  echo "  H5     : ${H5_PATH}"
  echo "  Out    : ${RESULTS_DIR}"

  if [[ ! -f "$INDEX_FILE" || ! -f "$DIRECTIONS_FILE" ]]; then
    echo "⏭️  Missing index/directions in $FD_SUBDIR — skipping"
    continue
  fi

  if ! compgen -G "${FD_SUBDIR}/*.mif" >/dev/null; then
    echo "⏭️  No subject .mif files in ${FD_SUBDIR} — skipping"
    continue
  fi

  mkdir -p "$RESULTS_DIR"

  echo "▶ confixel → ${H5_PATH}"

  if [[ -f "$H5_PATH" ]]; then
    echo "   ⚠️ Removing existing H5 before rebuild: $H5_PATH"
    rm -f "$H5_PATH"
  fi

  confixel \
    --index-file "${INDEX_FILE}" \
    --directions-file "${DIRECTIONS_FILE}" \
    --cohort-file "${CSV_PATH}" \
    --relative-root "${FD_SUBDIR}" \
    --output-hdf5 "${H5_PATH}"

  [[ -f "$H5_PATH" ]] || {
    echo "❌ HDF5 not created for ${ROI_NAME}"
    continue
  }

  echo "▶ ModelArray.lm (group + age + sex + MR_update)"

  H5_PATH="$H5_PATH" CSV_PATH="$CSV_PATH" RESULTS_DIR="$RESULTS_DIR" Rscript --vanilla - <<'EOF'
suppressPackageStartupMessages({
  library(ModelArray)
  if (!requireNamespace("rhdf5", quietly = TRUE)) {
    stop("Please install 'rhdf5'")
  }
  library(rhdf5)
})

h5 <- Sys.getenv("H5_PATH")
csv <- Sys.getenv("CSV_PATH")
outdir <- Sys.getenv("RESULTS_DIR")

scalars <- tryCatch(
  ModelArray::availableScalarTypes(h5),
  error = function(e) character()
)

if (!length(scalars)) {
  ls <- rhdf5::h5ls(h5)
  scalars <- unique(ls$name[ls$group == "/scalars"])
}

stopifnot(length(scalars) > 0)

pick <- if ("FD" %in% scalars) {
  "FD"
} else if ("fd" %in% scalars) {
  "fd"
} else {
  cand <- scalars[grep("fd", scalars, ignore.case = TRUE)]
  if (length(cand)) cand[[1]] else scalars[[1]]
}

message("  • Using scalar type: ", pick)

ph <- read.csv(csv, check.names = FALSE)
nms <- names(ph)

grp_col <- c("group", "groups", "Group", "GROUP")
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
  stop("Could not find MR-update column.")
}

if (!"MR_update" %in% names(ph)) {
  ph[["MR_update"]] <- ph[[mr_col[1]]]
}

ph[["MR_update"]] <- as.numeric(ph[["MR_update"]])

if (any(is.na(ph[["MR_update"]]))) {
  stop("MR_update contains NA/non-numeric values.")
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

use_z <- all(c("age_z", "age2_z") %in% names(ph))
use_orth <- ("age" %in% names(ph)) && ("age_squared_orth" %in% names(ph))

if (use_z) {
  fm <- FD ~ group + age_z + age2_z + sex + MR_update
  message("  • Using formula: FD ~ group + age_z + age2_z + sex + MR_update")
} else if (use_orth) {
  fm <- FD ~ group + age + I(age_squared_orth) + sex + MR_update
  message("  • Using formula: FD ~ group + age + I(age_squared_orth) + sex + MR_update")
} else {
  stop("Could not find expected age columns.")
}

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
if ("cores" %in% lm_formals) args[["cores"]] <- 1

res_df <- do.call(ModelArray::ModelArray.lm, args)

dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

writeResults(
  h5,
  df.output = res_df,
  analysis_name = "results_lm"
)
EOF

  # Step 2b: Patch HDF5 result column names for fixelstats_write
  echo "▶ Patching HDF5 result metadata for fixelstats_write"

  H5_PATH="$H5_PATH" python3 - <<'PY'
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

    if "colnames" in results_matrix.attrs:
        del results_matrix.attrs["colnames"]
    if "column_names" in results_matrix.attrs:
        del results_matrix.attrs["column_names"]

    results_matrix.attrs.create("colnames", np.asarray(colnames, dtype=dt))
    results_matrix.attrs.create("column_names", np.asarray(colnames, dtype=dt))

    print("  ✓ Patched:", results_path)
    print("  ✓ Attributes now:", list(results_matrix.attrs.keys()))
    print("  ✓ Number of column names:", len(colnames))
    print("  ✓ First few column names:", colnames[:8])
PY

  echo "▶ Cleaning old fixelstats outputs in ${RESULTS_DIR}"
  rm -f "${RESULTS_DIR}"/results_lm_*.mif

  echo "▶ fixelstats_write → ${RESULTS_DIR}"

  fixelstats_write \
    --index-file "${INDEX_FILE}" \
    --directions-file "${DIRECTIONS_FILE}" \
    --cohort-file "${CSV_PATH}" \
    --relative-root "${FD_SUBDIR}" \
    --analysis-name results_lm \
    --input-hdf5 "${H5_PATH}" \
    --output-dir "${RESULTS_DIR}"

  echo "▶ Cohen's d (group main effect)"

  TMAP=""

  for cand in \
    "${RESULTS_DIR}/results_lm_group.statistic.mif" \
    "${RESULTS_DIR}/results_lm_groups.statistic.mif" \
    $(ls "${RESULTS_DIR}"/results_lm_*group*.statistic.mif 2>/dev/null | head -n 1)
  do
    [[ -f "$cand" ]] && {
      TMAP="$cand"
      break
    }
  done

  if [[ -n "$TMAP" && "$N1" -gt 0 && "$N2" -gt 0 ]]; then
    echo "   • Using t-map: $(basename "$TMAP")  (N_TBI=$N1, N_CTRL=$N2, scale=$SCALE)"

    D_MAP="${RESULTS_DIR}/results_lm_group${OUT_SUFFIX}.d.mif"
    AD_MAP="${RESULTS_DIR}/results_lm_group${OUT_SUFFIX}.absd.mif"

    mrcalc "$TMAP" "$SCALE" -mult "$D_MAP" -force
    mrcalc "$D_MAP" -abs "$AD_MAP" -force
  else
    echo "   ℹ️ Could not compute d (no t-map or N1/N2=0) — skipping ${ROI_NAME}"
    continue
  fi

  echo "▶ Plots (${ROI_NAME})"

  D_MAP="${RESULTS_DIR}/results_lm_group${OUT_SUFFIX}.d.mif"
  AD_MAP="${RESULTS_DIR}/results_lm_group${OUT_SUFFIX}.absd.mif"

  fixel2voxel "$AD_MAP" max  "${RESULTS_DIR}/absd_vox_max${OUT_SUFFIX}.mif" -force
  fixel2voxel "$D_MAP"  mean "${RESULTS_DIR}/d_vox_mean${OUT_SUFFIX}.mif"   -force

  mrconvert "${RESULTS_DIR}/absd_vox_max${OUT_SUFFIX}.mif" "${RESULTS_DIR}/absd_vox_max${OUT_SUFFIX}.nii.gz" -force
  mrconvert "${RESULTS_DIR}/d_vox_mean${OUT_SUFFIX}.mif"   "${RESULTS_DIR}/d_vox_mean${OUT_SUFFIX}.nii.gz"   -force

  ROI_NAME="${ROI_NAME}" RESULTS_DIR="${RESULTS_DIR}" OUT_SUFFIX="${OUT_SUFFIX}" python3 - <<'PY'
import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

res = os.environ["RESULTS_DIR"]
roi = os.environ["ROI_NAME"]
suf = os.environ.get("OUT_SUFFIX", "")

absd_path = os.path.join(res, f"absd_vox_max{suf}.nii.gz")
dmean_path = os.path.join(res, f"d_vox_mean{suf}.nii.gz")

absd = nib.load(absd_path).get_fdata().ravel()
absd = absd[np.isfinite(absd) & (absd > 0)]

dmean = float(np.nanmean(nib.load(dmean_path).get_fdata()))
dmax = float(np.nanmax(nib.load(absd_path).get_fdata()))

plt.figure()
plt.hist(absd, bins=60)
plt.xlabel("|d|  (voxel max of fixel |d|)")
plt.ylabel("Voxel count")
plt.title(f"{roi} — distribution of |d|")
plt.tight_layout()
plt.savefig(os.path.join(res, f"{roi}_absd_hist{suf}.png"), dpi=200)
plt.close()

plt.figure(figsize=(4.5, 4))
plt.bar([roi], [dmean], width=0.5)
plt.axhline(0, lw=1)
plt.ylabel("Cohen's d (signed)")
plt.title(f"{roi} — summary d")
plt.text(
    0,
    dmean + (0.02 if dmean >= 0 else -0.04),
    f"d_mean={dmean:.3f}\n|d|max={dmax:.2f}",
    ha="center",
    va="bottom" if dmean >= 0 else "top",
)
plt.tight_layout()
plt.savefig(os.path.join(res, f"{roi}_d_summary{suf}.png"), dpi=200)
plt.close()

print("wrote:", os.path.join(res, f"{roi}_absd_hist{suf}.png"))
print("wrote:", os.path.join(res, f"{roi}_d_summary{suf}.png"))
PY

  summarize_group_effect "${ROI_NAME}" "${RESULTS_DIR}" "${GLOBAL_SUMMARY_CSV}"

  echo "✅ Finished: ${ROI_NAME}"
done

shopt -u nullglob

echo
echo "🎉 Done. Global summary CSV: ${GLOBAL_SUMMARY_CSV}"
