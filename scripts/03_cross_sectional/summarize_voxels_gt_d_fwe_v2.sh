#!/usr/bin/env bash
set -euo pipefail

# =========================================================
# Voxel-level ROI summary for |d| > THR
# FA_fwe + MD_fwe
# MR_update-adjusted outputs
#
# Summarises voxel-wise Cohen's d maps from ModelArray:
#   results_lm_group_MRupdate.d.nii.gz
#   results_lm_group_MRupdate.absd.nii.gz
#
# Example:
#   bash summarize_voxels_fwe_gt_d_v2.sh
#   TP=03-months bash summarize_voxels_fwe_gt_d_v2.sh
#   TP=12-months bash summarize_voxels_fwe_gt_d_v2.sh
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
#   TP=03-months bash summarize_voxels_fwe_gt_d_v2.sh
#   TP=12-months bash summarize_voxels_fwe_gt_d_v2.sh

TEMPLATE_ROOT="${TEMPLATE_ROOT:-/path/to/mTBI_Trondheim}"
TP="${TP:-00-admission}"

BASE="${TEMPLATE_ROOT}/${TP}/template_space/fod_template"


# ---- Analysis config ----------------------------------------

OUT_SUFFIX="${OUT_SUFFIX:-_MRupdate}"

# Per-ROI voxel FWE stats from modelarray_voxels_fwe_MRupdate script
ROI_ROOT_BASE="${BASE}/JHU_space/JHU_voxels_FWE/voxel_data_roi_fwe${OUT_SUFFIX}"

# JHU voxel masks in FA-template space
JHU_VOX_ROOT="${BASE}/JHU_space/FA_ROIs/nii"

# Cohen's d threshold
THR="${THR:-0.20}"
THR_TAG="${THR/./p}"   # 0.20 -> 0p20

OUT_CSV="${BASE}/JHU_space/group_effect_summary_voxels_fwe_gt${THR_TAG}${OUT_SUFFIX}.csv"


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


# ---- Debug ---------------------------------------------------

echo "=== PATH DEBUG ==="
echo "Script file    : $0"
echo "TEMPLATE_ROOT  : $TEMPLATE_ROOT"
echo "TP             : $TP"
echo "BASE           : $BASE"
echo "ROI_ROOT_BASE  : $ROI_ROOT_BASE"
echo "JHU_VOX_ROOT   : $JHU_VOX_ROOT"
echo "OUT_SUFFIX     : $OUT_SUFFIX"
echo "THR            : $THR"
echo "OUT_CSV        : $OUT_CSV"
echo "USE_MTBI_ONLY  : $USE_MTBI_ONLY"
echo "=================="


# ---- Basic checks -------------------------------------------

[[ -d "$BASE" ]] || {
  echo "❌ BASE not found: $BASE"
  exit 1
}

[[ -d "$ROI_ROOT_BASE" ]] || {
  echo "❌ ROI_ROOT_BASE not found: $ROI_ROOT_BASE"
  echo
  echo "Check available folders with:"
  echo "find ${BASE} -maxdepth 4 -type d | sort | grep voxel_data_roi_fwe"
  exit 1
}

[[ -d "$JHU_VOX_ROOT" ]] || {
  echo "❌ JHU_VOX_ROOT not found: $JHU_VOX_ROOT"
  echo
  echo "Check ROI mask folders with:"
  echo "find ${BASE}/JHU_space -maxdepth 4 -type f -name '*FAtemplate_bin.nii.gz' | head"
  exit 1
}

mkdir -p "$(dirname "$OUT_CSV")"


# ---- CSV header ---------------------------------------------

echo "roi,metric,n_total_vox,n_vox_|d|>${THR},frac_vox_|d|>${THR},mean_d_gt,median_d_gt,sd_d_gt,min_d_gt,max_d_gt,mean_abs_d_gt,sum_abs_d_gt,weighted_excess_sum,weighted_focality,n_pos_gt,n_neg_gt,frac_pos_gt,frac_neg_gt" > "$OUT_CSV"


# ---- Helpers ------------------------------------------------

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

first_token() {
  awk 'NF{print $1; exit}'
}

as_int() {
  awk 'NF{printf "%d\n", int($1+0); exit} END{if(NR==0) print 0}'
}

as_float_or_nan() {
  awk 'NF{print $1; exit} END{if(NR==0) print "nan"}'
}


# ---- Main loop ----------------------------------------------

shopt -s nullglob

ROI_DIRS=("${ROI_ROOT_BASE}"/*)

if [[ ${#ROI_DIRS[@]} -eq 0 ]]; then
  echo "⛔ No ROI folders under ${ROI_ROOT_BASE}"
  exit 1
fi

echo "Found ${#ROI_DIRS[@]} ROI folders."

METRICS=(FA_fwe MD_fwe)

for RDIR in "${ROI_DIRS[@]}"; do
  [[ -d "$RDIR" ]] || continue

  ROI="$(basename "$RDIR")"

  in_keep "$ROI" || {
    echo "⏭️  ${ROI}: not in mTBI subset"
    continue
  }

  MASK="${JHU_VOX_ROOT}/${ROI}_FAtemplate_bin.nii.gz"

  if [[ ! -f "$MASK" ]]; then
    echo "⏭️  ${ROI}: missing ROI mask ${MASK} — skipping"
    continue
  fi

  echo "▶ ROI ${ROI}"

  n_total=$(mrstats "$MASK" -mask "$MASK" -output count 2>/dev/null | first_token | as_int)

  for METRIC in "${METRICS[@]}"; do
    RES="${RDIR}/${METRIC}_stats_${ROI}${OUT_SUFFIX}"

    D="${RES}/results_lm_group${OUT_SUFFIX}.d.nii.gz"
    ABSD="${RES}/results_lm_group${OUT_SUFFIX}.absd.nii.gz"

    # Fallback for older unsuffixed outputs
    if [[ ! -f "$D" && -f "${RES}/results_lm_group.d.nii.gz" ]]; then
      D="${RES}/results_lm_group.d.nii.gz"
    fi

    if [[ ! -f "$ABSD" && -f "${RES}/results_lm_group.absd.nii.gz" ]]; then
      ABSD="${RES}/results_lm_group.absd.nii.gz"
    fi

    if [[ ! -f "$D" || ! -f "$ABSD" ]]; then
      echo "   ⏭️  ${ROI} ${METRIC}: missing d/absd maps in ${RES} — skipping"
      echo "      Expected D   : ${RES}/results_lm_group${OUT_SUFFIX}.d.nii.gz"
      echo "      Expected |D| : ${RES}/results_lm_group${OUT_SUFFIX}.absd.nii.gz"
      echo "      Fallback D   : ${RES}/results_lm_group.d.nii.gz"
      echo "      Fallback |D| : ${RES}/results_lm_group.absd.nii.gz"
      continue
    fi

    echo "   ▶ ${ROI} ${METRIC}"
    echo "      D map   : $D"
    echo "      |D| map : $ABSD"

    TMP="${RES}/_tmp_vox_gt${THR_TAG}${OUT_SUFFIX}"
    mkdir -p "$TMP"

    # --------------------------------------------------
    # 1) Count voxels in ROI with |d| > THR
    # --------------------------------------------------
    mrcalc "$ABSD" "$THR" -gt "${TMP}/mask_gt_raw.nii.gz" -force
    mrcalc "${TMP}/mask_gt_raw.nii.gz" "$MASK" -mult "${TMP}/mask_gt.nii.gz" -force

    n_gt=$(mrstats "${TMP}/mask_gt.nii.gz" -mask "${TMP}/mask_gt.nii.gz" -output count 2>/dev/null | first_token | as_int)

    # -------------------------------------------
    # 2) Sign masks within ROI & |d| > THR
    # -------------------------------------------
    mrcalc "$D" 0 -gt "${TMP}/pos_raw.nii.gz" -force
    mrcalc "$D" 0 -lt "${TMP}/neg_raw.nii.gz" -force

    mrcalc "${TMP}/pos_raw.nii.gz" "${TMP}/mask_gt.nii.gz" -mult "${TMP}/mask_pos_gt.nii.gz" -force
    mrcalc "${TMP}/neg_raw.nii.gz" "${TMP}/mask_gt.nii.gz" -mult "${TMP}/mask_neg_gt.nii.gz" -force

    mrcalc "$D" "${TMP}/mask_gt.nii.gz" -mult "${TMP}/d_gt.nii.gz" -force

    n_pos=$(mrstats "${TMP}/mask_pos_gt.nii.gz" -mask "${TMP}/mask_pos_gt.nii.gz" -output count 2>/dev/null | first_token | as_int)
    n_neg=$(mrstats "${TMP}/mask_neg_gt.nii.gz" -mask "${TMP}/mask_neg_gt.nii.gz" -output count 2>/dev/null | first_token | as_int)

    # -------------------------------------------
    # 3) Summary stats + weighted focality
    # -------------------------------------------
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
      frac_gt=$(awk -v a="$n_gt" -v b="$n_total" 'BEGIN{printf "%.8f", (b>0)?a/b:0}')
      frac_pos=$(awk -v a="$n_pos" -v b="$n_gt" 'BEGIN{printf "%.8f", (b>0)?a/b:0}')
      frac_neg=$(awk -v a="$n_neg" -v b="$n_gt" 'BEGIN{printf "%.8f", (b>0)?a/b:0}')

      mean_d=$(mrstats "${TMP}/d_gt.nii.gz" -mask "${TMP}/mask_gt.nii.gz" -output mean 2>/dev/null | first_token | as_float_or_nan)
      median_d=$(mrstats "${TMP}/d_gt.nii.gz" -mask "${TMP}/mask_gt.nii.gz" -output median 2>/dev/null | first_token | as_float_or_nan)
      sd_d=$(mrstats "${TMP}/d_gt.nii.gz" -mask "${TMP}/mask_gt.nii.gz" -output std 2>/dev/null | first_token | as_float_or_nan)
      min_d=$(mrstats "${TMP}/d_gt.nii.gz" -mask "${TMP}/mask_gt.nii.gz" -output min 2>/dev/null | first_token | as_float_or_nan)
      max_d=$(mrstats "${TMP}/d_gt.nii.gz" -mask "${TMP}/mask_gt.nii.gz" -output max 2>/dev/null | first_token | as_float_or_nan)

      mean_abs=$(mrstats "$ABSD" -mask "${TMP}/mask_gt.nii.gz" -output mean 2>/dev/null | first_token | as_float_or_nan)

      sum_abs=$(awk -v m="$mean_abs" -v n="$n_gt" 'BEGIN{if(m=="nan"){print "nan"} else {printf "%.8f", m*n}}')
      w_excess=$(awk -v s="$sum_abs" -v thr="$THR" -v n="$n_gt" 'BEGIN{if(s=="nan"){print "nan"} else {printf "%.8f", s - thr*n}}')
      w_foc=$(awk -v ex="$w_excess" -v nt="$n_total" 'BEGIN{if(ex=="nan"){print "nan"} else {printf "%.8f", (nt>0)?ex/nt:0}}')
    fi

    echo "${ROI},${METRIC},${n_total},${n_gt},${frac_gt},${mean_d},${median_d},${sd_d},${min_d},${max_d},${mean_abs},${sum_abs},${w_excess},${w_foc},${n_pos},${n_neg},${frac_pos},${frac_neg}" >> "$OUT_CSV"

    rm -rf "$TMP"
  done
done

shopt -u nullglob

echo
echo "✅ Wrote voxel FWE summary CSV: ${OUT_CSV}"
