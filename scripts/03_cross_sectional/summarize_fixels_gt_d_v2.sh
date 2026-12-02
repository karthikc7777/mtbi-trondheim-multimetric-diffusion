#!/usr/bin/env bash
set -euo pipefail

# =========================================================
# Fixel-level ROI summary for |d| > THR  (FD)
# CSD3 / mTBI_Trondheim / MR_update-adjusted outputs
#
# Summarises ModelArray FD fixel Cohen's d maps:
#   results_lm_group_MRupdate.d.mif
#   results_lm_group_MRupdate.absd.mif
#
# Metrics:
#   mean_abs_d_gt       = mean(|d|) within |d|>THR
#   sum_abs_d_gt        = mean_abs_d_gt * n_gt
#   weighted_excess_sum = sum_abs_d_gt - THR * n_gt
#   weighted_focality   = weighted_excess_sum / n_total_fixels
#
# Example usage:
#   bash summarize_fixels_gt_d_v2.sh
#   TP=03-months bash summarize_fixels_gt_d_v2.sh
#   TP=12-months bash summarize_fixels_gt_d_v2.sh
# =========================================================


# ---- CSD3/HPC environment -----------------------------------

source /etc/profile.d/modules.sh 2>/dev/null || true
module load mrtrix || {
  echo "❌ Could not load MRtrix module"
  exit 1
}

command -v mrcalc >/dev/null 2>&1 || {
  echo "❌ mrcalc not found. Check 'module load mrtrix'."
  exit 1
}

command -v mrstats >/dev/null 2>&1 || {
  echo "❌ mrstats not found. Check 'module load mrtrix'."
  exit 1
}

command -v mrconvert >/dev/null 2>&1 || {
  echo "❌ mrconvert not found. Check 'module load mrtrix'."
  exit 1
}

mrconvert -version


# ---- Project paths ------------------------------------------
# Override at runtime if needed:
#   TP=03-months bash summarize_fixels_gt_d_v2.sh
#   TEMPLATE_ROOT=/some/path TP=12-months bash summarize_fixels_gt_d_v2.sh

TEMPLATE_ROOT="${TEMPLATE_ROOT:-/path/to/mTBI_Trondheim}"
TP="${TP:-00-admission}"

BASE="${TEMPLATE_ROOT}/${TP}/template_space/fod_template"

# Fixel ROI root
ROI_ROOT="${BASE}/JHU_space/JHU_fixels_raw_FAreg"

# MR-update output suffix from the modelarray script
OUT_SUFFIX="${OUT_SUFFIX:-_MRupdate}"

# ModelArray results folder and d-map names
RESULTS_SUBDIR="results_lm_fd_sm_sifted${OUT_SUFFIX}"
D_BASENAME="results_lm_group${OUT_SUFFIX}.d.mif"
ABSD_BASENAME="results_lm_group${OUT_SUFFIX}.absd.mif"

# Threshold for |d|
THR="${THR:-0.20}"
THR_TAG="${THR/./p}"

# Output CSV
OUT_CSV="${BASE}/JHU_space/group_effect_summary_fixels_gt${THR_TAG}_FD_FAreg${OUT_SUFFIX}.csv"


# ---- Optional ROI subset ------------------------------------

USE_MTBI_ONLY="${USE_MTBI_ONLY:-false}"

MTBI_KEEP=(
  genu_CC body_CC splenium_CC
  ACR_l ACR_r ALIC_l ALIC_r
  SLF_l SLF_r IFOF_l IFOF_r UF_l UF_r
  CG_l CG_r
  PLIC_l PLIC_r RLIC_l RLIC_r
  SCP_l SCP_r MCP
  Fx
)


# ---- Debug paths --------------------------------------------

echo "=== PATH DEBUG ==="
echo "Script file      : $0"
echo "TEMPLATE_ROOT    : $TEMPLATE_ROOT"
echo "TP               : $TP"
echo "BASE             : $BASE"
echo "ROI_ROOT         : $ROI_ROOT"
echo "RESULTS_SUBDIR   : $RESULTS_SUBDIR"
echo "D_BASENAME       : $D_BASENAME"
echo "ABSD_BASENAME    : $ABSD_BASENAME"
echo "THR              : $THR"
echo "OUT_CSV          : $OUT_CSV"
echo "USE_MTBI_ONLY    : $USE_MTBI_ONLY"
echo "=================="


# ---- Basic checks -------------------------------------------

[[ -d "$BASE" ]] || {
  echo "❌ BASE not found: $BASE"
  exit 1
}

[[ -d "$ROI_ROOT" ]] || {
  echo "❌ ROI_ROOT not found: $ROI_ROOT"
  echo
  echo "Try checking available JHU folders with:"
  echo "find ${BASE}/JHU_space -maxdepth 3 -type d | sort"
  exit 1
}

mkdir -p "$(dirname "$OUT_CSV")"


# ---- CSV header ---------------------------------------------

echo "roi,metric,n_total_fixels,n_fixels_|d|>${THR},frac_fixels_|d|>${THR},mean_d_gt,median_d_gt,sd_d_gt,min_d_gt,max_d_gt,mean_abs_d_gt,sum_abs_d_gt,weighted_excess_sum,weighted_focality,n_pos_gt,n_neg_gt,frac_pos_gt,frac_neg_gt" \
> "$OUT_CSV"


# ---- Helpers ------------------------------------------------

first_token() {
  awk 'NF{print $1; exit}'
}

as_int() {
  awk 'NF{printf "%d\n", int($1+0); exit} END{if(NR==0) print 0}'
}

as_float_or_nan() {
  awk 'NF{print $1; exit} END{if(NR==0) print "nan"}'
}

in_keep() {
  local val="$1"

  if [[ "$USE_MTBI_ONLY" == "true" ]]; then
    for k in "${MTBI_KEEP[@]}"; do
      [[ "$k" == "$val" ]] && return 0
    done
    return 1
  else
    return 0
  fi
}


# ---- Main loop ----------------------------------------------

shopt -s nullglob

ROI_DIRS=("${ROI_ROOT}"/*)

if [[ ${#ROI_DIRS[@]} -eq 0 ]]; then
  echo "⛔ No ROI folders under ${ROI_ROOT}"
  exit 1
fi

echo "Found ${#ROI_DIRS[@]} ROI folders."

for RDIR in "${ROI_DIRS[@]}"; do
  [[ -d "$RDIR" ]] || continue

  ROI="$(basename "$RDIR")"

  in_keep "$ROI" || {
    echo "⏭️  ${ROI}: not in subset"
    continue
  }

  RRES="${RDIR}/${RESULTS_SUBDIR}"

  D="${RRES}/${D_BASENAME}"
  ABSD="${RRES}/${ABSD_BASENAME}"

  if [[ ! -d "$RRES" ]]; then
    echo "⏭️  ${ROI}: missing results directory: ${RRES}"
    continue
  fi

  if [[ ! -f "$D" || ! -f "$ABSD" ]]; then
    echo "⏭️  ${ROI}: missing d/absd maps"
    echo "     Expected D   : $D"
    echo "     Expected |D| : $ABSD"
    continue
  fi

  echo "▶ ${ROI}"

  TMP="${RRES}/_tmp_fix_gt${THR_TAG}${OUT_SUFFIX}"
  mkdir -p "$TMP"

  # -----------------------------------
  # Masks
  # -----------------------------------
  # All fixels in this ROI: ABSD >= 0
  # Thresholded fixels: ABSD > THR
  mrcalc "$ABSD" 0 -ge "${TMP}/mask_all.mif" -force
  mrcalc "$ABSD" "$THR" -gt "${TMP}/mask_gt.mif" -force

  # Direction of signed d among thresholded fixels
  mrcalc "$D" 0 -gt "${TMP}/pos_raw.mif" -force
  mrcalc "$D" 0 -lt "${TMP}/neg_raw.mif" -force

  mrcalc "${TMP}/pos_raw.mif" "${TMP}/mask_gt.mif" -mult "${TMP}/mask_pos_gt.mif" -force
  mrcalc "${TMP}/neg_raw.mif" "${TMP}/mask_gt.mif" -mult "${TMP}/mask_neg_gt.mif" -force

  # Signed d restricted to thresholded fixels
  mrcalc "$D" "${TMP}/mask_gt.mif" -mult "${TMP}/d_gt.mif" -force

  # -----------------------------------
  # Counts
  # -----------------------------------
  n_total=$(mrstats "${TMP}/mask_all.mif" -output count | first_token | as_int)
  n_gt=$(mrstats "${TMP}/mask_gt.mif" -output count | first_token | as_int)
  n_pos=$(mrstats "${TMP}/mask_pos_gt.mif" -output count | first_token | as_int)
  n_neg=$(mrstats "${TMP}/mask_neg_gt.mif" -output count | first_token | as_int)

  if [[ "$n_total" -eq 0 || "$n_gt" -eq 0 ]]; then
    frac_gt="0"
    frac_pos="0"
    frac_neg="0"

    mean_d="nan"
    median_d="nan"
    sd_d="nan"
    min_d="nan"
    max_d="nan"

    mean_abs="nan"
    sum_abs="nan"
    w_excess="nan"
    w_foc="nan"
  else
    frac_gt=$(awk -v a="$n_gt" -v b="$n_total" 'BEGIN{printf "%.8f", a/b}')
    frac_pos=$(awk -v a="$n_pos" -v b="$n_gt" 'BEGIN{printf "%.8f", a/b}')
    frac_neg=$(awk -v a="$n_neg" -v b="$n_gt" 'BEGIN{printf "%.8f", a/b}')

    mean_d=$(mrstats "${TMP}/d_gt.mif" -mask "${TMP}/mask_gt.mif" -output mean | first_token | as_float_or_nan)
    median_d=$(mrstats "${TMP}/d_gt.mif" -mask "${TMP}/mask_gt.mif" -output median | first_token | as_float_or_nan)
    sd_d=$(mrstats "${TMP}/d_gt.mif" -mask "${TMP}/mask_gt.mif" -output std | first_token | as_float_or_nan)
    min_d=$(mrstats "${TMP}/d_gt.mif" -mask "${TMP}/mask_gt.mif" -output min | first_token | as_float_or_nan)
    max_d=$(mrstats "${TMP}/d_gt.mif" -mask "${TMP}/mask_gt.mif" -output max | first_token | as_float_or_nan)

    # Weighted focality components
    mean_abs=$(mrstats "$ABSD" -mask "${TMP}/mask_gt.mif" -output mean | first_token | as_float_or_nan)
    sum_abs=$(awk -v m="$mean_abs" -v n="$n_gt" 'BEGIN{printf "%.8f", m*n}')
    w_excess=$(awk -v s="$sum_abs" -v t="$THR" -v n="$n_gt" 'BEGIN{printf "%.8f", s - t*n}')
    w_foc=$(awk -v e="$w_excess" -v nt="$n_total" 'BEGIN{printf "%.8f", e/nt}')
  fi

  echo "${ROI},FD,${n_total},${n_gt},${frac_gt},${mean_d},${median_d},${sd_d},${min_d},${max_d},${mean_abs},${sum_abs},${w_excess},${w_foc},${n_pos},${n_neg},${frac_pos},${frac_neg}" \
  >> "$OUT_CSV"

  rm -rf "$TMP"
done

shopt -u nullglob

echo
echo "✅ Wrote: ${OUT_CSV}"
