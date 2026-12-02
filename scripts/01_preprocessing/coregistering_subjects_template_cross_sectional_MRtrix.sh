#!/usr/bin/env bash
set -euo pipefail

### ── User-configurable paths ──────────────────────────────────────────────
BASE_DIR="/path/to/mTBI_Trondheim/00-admission/subject_space"
TEMPLATE_FOD="/path/to/mTBI_Trondheim/00-admission/template_space/fod_template/wmfod_template.mif"
SUBJECT_LIST="/path/to/mTBI_Trondheim/00-admission/template_space/fod_template/subject_list.txt"
# Optional: template WM mask (leave empty if you don't have one)
TEMPLATE_MASK=""
### ────────────────────────────────────────────────────────────────────────

# Parallelism knobs for your 4c / 32GB box
JOBS="${JOBS:-1}"                         # subjects in parallel
THREADS_PER_TASK="${THREADS_PER_TASK:-5}" # MRtrix threads per subject (safe default = 3–5)

# Optional: light smoothing (registration copy only). Set SMOOTH_FWHM=1.25 to enable.
SMOOTH_FWHM="${SMOOTH_FWHM:-0}"

# CLI: allow quick overrides
START_INDEX=0
END_INDEX=-1
TEST_MODE=0
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [--jobs N] [--threads N] [--start I] [--end J] [--test] [--dry-run]

  --jobs N       Number of subjects in parallel (default: $JOBS)
  --threads N    Threads per subject for MRtrix (default: $THREADS_PER_TASK)
  --start I      Start index (0-based) in subject_list.txt (default: 0)
  --end J        End index (inclusive, -1 => to end) (default: -1)
  --test         Pick a single subject interactively
  --dry-run      Print commands but do not execute
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs)        JOBS="$2"; shift 2 ;;
    --threads)     THREADS_PER_TASK="$2"; shift 2 ;;
    --start)       START_INDEX="$2"; shift 2 ;;
    --end)         END_INDEX="$2"; shift 2 ;;
    --test)        TEST_MODE=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

# Check dependencies
need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing '$1' in PATH"; exit 1; }; }
need mrregister; need mrtransform; need mrcalc; need mrstats
need mrconvert; need mrfilter
command -v mrgrid >/dev/null 2>&1 || true
need find; need awk; need sort; need sed

HAVE_PARALLEL=0; command -v parallel >/dev/null 2>&1 && HAVE_PARALLEL=1

# Ensure base directory exists
[ -d "$BASE_DIR" ] || { echo "Base dir not found: $BASE_DIR"; exit 1; }

# Subject list (now regenerates if file is missing OR empty)
if [ ! -s "$SUBJECT_LIST" ]; then
  echo "Generating subject list from $BASE_DIR ..."
  mkdir -p "$(dirname "$SUBJECT_LIST")"
  find "$BASE_DIR" -mindepth 1 -maxdepth 1 -type d | sort > "$SUBJECT_LIST"
  echo "Saved to $SUBJECT_LIST"
fi

NUM_SUBJECTS=$(wc -l < "$SUBJECT_LIST" | awk '{print $1}')
[ "$NUM_SUBJECTS" -gt 0 ] || { echo "No subject directories under $BASE_DIR"; exit 1; }

# Bound end index
if [ "$END_INDEX" -lt 0 ] || [ "$END_INDEX" -ge "$NUM_SUBJECTS" ]; then
  END_INDEX=$((NUM_SUBJECTS - 1))
fi

# Test mode
if [ "$TEST_MODE" -eq 1 ]; then
  echo "=== TEST MODE ==="
  echo "Number of subjects: $NUM_SUBJECTS"
  read -rp "Enter subject index (0..$((NUM_SUBJECTS-1))): " LOCAL_ID
  if ! [[ "$LOCAL_ID" =~ ^[0-9]+$ ]] || [ "$LOCAL_ID" -ge "$NUM_SUBJECTS" ]; then
    echo "Invalid subject index"; exit 1
  fi
  START_INDEX="$LOCAL_ID"; END_INDEX="$LOCAL_ID"; JOBS=1
fi

[ -f "$TEMPLATE_FOD" ] || { echo "Template FOD not found: $TEMPLATE_FOD"; exit 1; }
[ "$START_INDEX" -le "$END_INDEX" ] || { echo "start > end"; exit 1; }

# Prepare a truncated lmax=4 template copy once (registration only)
TEMPLATE_DIR="$(dirname "$TEMPLATE_FOD")"
TEMPLATE_FOD_REG="$TEMPLATE_DIR/wmfod_template_lmax4_forReg.mif"
if [ ! -f "$TEMPLATE_FOD_REG" ]; then
  echo "Creating lmax=4 template copy for registration: $TEMPLATE_FOD_REG"
  mrconvert "$TEMPLATE_FOD" -coord 3 0:14 -datatype float32 "$TEMPLATE_FOD_REG"
fi

# Slice subject range
SLICE_FILE="$(mktemp)"
sed -n "$((START_INDEX+1)),$((END_INDEX+1))p" "$SUBJECT_LIST" > "$SLICE_FILE"

echo "=== Configuration ==="
echo "Subjects: $((END_INDEX-START_INDEX+1)) of $NUM_SUBJECTS (indexes $START_INDEX..$END_INDEX)"
echo "Parallel jobs: $JOBS"
echo "Threads per subject: $THREADS_PER_TASK"
echo "Template FOD: $TEMPLATE_FOD"
[ -n "$TEMPLATE_MASK" ] && echo "Template mask: $TEMPLATE_MASK" || echo "Template mask: (none)"
echo "Dry run: $DRY_RUN"
echo

process_subject() {
  local SUBJECT_DIR="$1"
  local SUBJECT_NAME
  SUBJECT_NAME="$(basename "$SUBJECT_DIR")"
  echo "── Processing: ${SUBJECT_NAME}"

  local FOD_IN="$SUBJECT_DIR/wmfod_norm_padded.mif"
  local MASK_IN="$SUBJECT_DIR/mask_padded.mif"
  if [ ! -f "$FOD_IN" ] || [ ! -f "$MASK_IN" ]; then
    echo "   Skipping $SUBJECT_NAME (missing required files: wmfod_norm_padded.mif / mask_padded.mif)"; return 0
  fi

  local WARP_S2T="$SUBJECT_DIR/subject2template_warp.mif"
  local WARP_T2S="$SUBJECT_DIR/template2subject_warp.mif"
  local FOD_IN_TEMP_NR="$SUBJECT_DIR/fod_in_template_space_NOT_REORIENTED.mif"
  local ERR_MAP="$SUBJECT_DIR/fod_error_map.mif"
  local ABS_ERR_MAP="$SUBJECT_DIR/fod_abs_error_map.mif"
  local QC_CSV="$SUBJECT_DIR/qc_metrics.csv"

  # Skip if already done
  if [ -f "$QC_CSV" ] && [ -s "$QC_CSV" ]; then
    echo "   QC exists → $QC_CSV ; skipping"
    return 0
  fi

  # Make lmax=4 registration copy (subject space). Optionally smooth.
  local FOD_REG="$SUBJECT_DIR/fod_lmax4_forReg.mif"
  if [ ! -f "$FOD_REG" ]; then
    mrconvert "$FOD_IN" -coord 3 0:14 -datatype float32 "$FOD_REG"
  fi
  if awk "BEGIN{exit !($SMOOTH_FWHM>0)}"; then
    local FOD_REG_S="$SUBJECT_DIR/fod_lmax4_forReg_s.mif"
    [ -f "$FOD_REG_S" ] || mrfilter "$FOD_REG" smooth -fwhm "$SMOOTH_FWHM" "$FOD_REG_S"
    FOD_REG="$FOD_REG_S"
  fi

  # Build mrregister command (cap detail at lmax=4, noise-tolerant pyramid)
  local CMD1=( mrregister -type rigid_affine_nonlinear
               "$FOD_REG" "$TEMPLATE_FOD_REG"
               -mask1 "$MASK_IN"
               -nl_scale 0.2,0.4,0.7,1.00
               -nl_lmax 0,2,2,4
               -nl_niter 80,60,45,45
               -nl_grad_step 0.25
               -nl_warp "$WARP_S2T" "$WARP_T2S"
               -nthreads "$THREADS_PER_TASK" -info )

  # Add template mask if provided
  if [ -n "$TEMPLATE_MASK" ] && [ -f "$TEMPLATE_MASK" ]; then
    CMD1=( mrregister -type rigid_affine_nonlinear
           "$FOD_REG" "$TEMPLATE_FOD_REG"
           -mask1 "$MASK_IN" -mask2 "$TEMPLATE_MASK"
           -nl_scale 0.2,0.4,0.7,1.00
           -nl_lmax 0,2,2,4
           -nl_niter 80,60,45,45
           -nl_grad_step 0.25
           -nl_warp "$WARP_S2T" "$WARP_T2S"
           -nthreads "$THREADS_PER_TASK" -info )
  fi

  local CMD2=( mrtransform "$FOD_IN" -warp "$WARP_S2T" -reorient_fod no
               -nthreads "$THREADS_PER_TASK" "$FOD_IN_TEMP_NR" )
  local CMD3=( mrcalc "$FOD_IN_TEMP_NR" "$TEMPLATE_FOD" -sub "$ERR_MAP" )
  local CMD4=( mrcalc "$ERR_MAP" -abs "$ABS_ERR_MAP" )

  if [ "$DRY_RUN" -eq 1 ]; then
    printf '   DRY-RUN: %q ' "${CMD1[@]}"; echo
    printf '   DRY-RUN: %q ' "${CMD2[@]}"; echo
    printf '   DRY-RUN: %q ' "${CMD3[@]}"; echo
    printf '   DRY-RUN: %q ' "${CMD4[@]}"; echo
  else
    "${CMD1[@]}"
    "${CMD2[@]}"
    "${CMD3[@]}"
    "${CMD4[@]}"
    local MEAN_ERROR
    if [ -n "$TEMPLATE_MASK" ] && [ -f "$TEMPLATE_MASK" ]; then
      MEAN_ERROR="$(mrstats "$ABS_ERR_MAP" -mask "$TEMPLATE_MASK" -output mean)"
    else
      MEAN_ERROR="$(mrstats "$ABS_ERR_MAP" -output mean)"
    fi
    echo "${SUBJECT_NAME},${MEAN_ERROR}" > "$QC_CSV"
    echo "   Wrote $QC_CSV (mean_abs_error=${MEAN_ERROR})"
  fi
}

export -f process_subject
export THREADS_PER_TASK TEMPLATE_FOD TEMPLATE_FOD_REG TEMPLATE_MASK SMOOTH_FWHM DRY_RUN

# Run
if [ "$HAVE_PARALLEL" -eq 1 ] && [ "$JOBS" -gt 1 ] && [ "$DRY_RUN" -eq 0 ]; then
  echo "Using GNU parallel (-j $JOBS)"
  parallel --jobs "$JOBS" --halt soon,fail=1 process_subject :::: "$SLICE_FILE"
else
  [ "$HAVE_PARALLEL" -eq 0 ] && echo "GNU parallel not found → running sequentially"
  while IFS= read -r SUBJECT_DIR; do
    [ -z "$SUBJECT_DIR" ] && continue
    process_subject "$SUBJECT_DIR"
  done < "$SLICE_FILE"
fi

rm -f "$SLICE_FILE"

# Aggregate per-subject QC
OUT_ALL="$(dirname "$SUBJECT_LIST")/qc_metrics_all_subjects.csv"
echo "subject,mean_abs_error" > "$OUT_ALL"
find "$BASE_DIR" -type f -name "qc_metrics.csv" -print0 \
  | xargs -0 awk -F, 'NF==2 && $2 ~ /^[0-9.eE+-]+$/ {print $0}' \
  | sort >> "$OUT_ALL"

echo "Done. Aggregated QC: $OUT_ALL"

