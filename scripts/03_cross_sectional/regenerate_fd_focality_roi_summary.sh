#!/usr/bin/env bash
set -euo pipefail

# ==========================================================
# Regenerate FD focality ROI summary CSVs for ALL timepoints
# Current CSD3 / mTBI_Trondheim / MR_update-adjusted version
#
# Reads:
#   <TP>/template_space/fod_template/JHU_space/JHU_fixels_raw_FAreg/<ROI>/
#     results_lm_fd_sm_sifted_MRupdate/
#       index.mif
#       results_lm_group_MRupdate.d.mif
#       group_absd_gt20_MRupdate.mif
#
# Writes:
#   <TP>/template_space/fod_template/JHU_space/
#     group_effect_summary_fixels_gt0p20_FD_FAreg_MRupdate.csv
#
# Includes:
#   n_total_fixels
#   n_fixels_|d|>0.20
#   frac_fixels_|d|>0.20
#   signed d summaries
#   mean_abs_d_gt
#   sum_abs_d_gt
#   weighted_excess_sum
#   weighted_focality
# ==========================================================

# ---- CONFIG -------------------------------------------------

TEMPLATE_ROOT="${TEMPLATE_ROOT:-/path/to/mTBI_Trondheim}"

TIMEPOINTS=("00-admission" "03-months" "12-months")

THR="${THR:-0.20}"
THR_TAG="${THR/./p}"     # 0.20 -> 0p20
THR_SHORT="20"           # for group_absd_gt20_MRupdate.mif

OUT_SUFFIX="${OUT_SUFFIX:-_MRupdate}"

REL_JHU_FD_DIR="JHU_space/JHU_fixels_raw_FAreg"
RES_DIRNAME="results_lm_fd_sm_sifted${OUT_SUFFIX}"

D_BASENAME="results_lm_group${OUT_SUFFIX}.d.mif"
ABSD_BASENAME="results_lm_group${OUT_SUFFIX}.absd.mif"

OUT_BASENAME="group_effect_summary_fixels_gt${THR_TAG}_FD_FAreg${OUT_SUFFIX}.csv"

# ------------------------------------------------------------

source /etc/profile.d/modules.sh 2>/dev/null || true
module load mrtrix || {
  echo "❌ Could not load MRtrix module"
  exit 1
}

command -v mrcalc >/dev/null 2>&1 || { echo "❌ mrcalc not found"; exit 1; }
command -v mrstats >/dev/null 2>&1 || { echo "❌ mrstats not found"; exit 1; }
command -v mrinfo >/dev/null 2>&1 || { echo "❌ mrinfo not found"; exit 1; }
command -v mrconvert >/dev/null 2>&1 || { echo "❌ mrconvert not found"; exit 1; }

mrconvert -version

hdr() {
  echo "roi,metric,n_total_fixels,n_fixels_|d|>${THR},frac_fixels_|d|>${THR},mean_d_gt,median_d_gt,sd_d_gt,min_d_gt,max_d_gt,mean_abs_d_gt,sum_abs_d_gt,weighted_excess_sum,weighted_focality,n_pos_gt,n_neg_gt,frac_pos_gt,frac_neg_gt"
}

first_num_or_zero() {
  awk 'NF{print $1; exit} END{if(NR==0) print 0}'
}

first_float_or_nan() {
  awk 'NF{print $1; exit} END{if(NR==0) print "nan"}'
}

sum_from_mean_count() {
  local mean="$1"
  local cnt="$2"
  awk -v m="$mean" -v c="$cnt" 'BEGIN{printf "%.8f", (m+0)*(c+0)}'
}

count_mask_fixels() {
  local mask="$1"
  local mean cnt

  mean=$(mrcalc "$mask" 0 -gt - 2>/dev/null | mrstats - -output mean 2>/dev/null | first_num_or_zero) || mean=0
  cnt=$(mrcalc "$mask" 0 -gt - 2>/dev/null | mrstats - -output count 2>/dev/null | first_num_or_zero) || cnt=0

  sum_from_mean_count "$mean" "$cnt" | awk '{printf "%d", int($1+0.5)}'
}

count_total_fixels() {
  local idx="$1"
  local size4 nvol

  size4=$(mrinfo "$idx" -size 2>/dev/null || echo "")
  nvol=$(echo "$size4" | awk '{print $4}')

  if [[ -n "${nvol:-}" && "$nvol" =~ ^[0-9]+$ && "$nvol" -ge 2 ]]; then
    local mean cnt
    mean=$(mrconvert "$idx" -coord 3 1 -quiet - 2>/dev/null | mrstats - -output mean 2>/dev/null | first_num_or_zero) || mean=0
    cnt=$(mrconvert "$idx" -coord 3 1 -quiet - 2>/dev/null | mrstats - -output count 2>/dev/null | first_num_or_zero) || cnt=0
    sum_from_mean_count "$mean" "$cnt" | awk '{printf "%d", int($1+0.5)}'
  else
    local mean cnt
    mean=$(mrcalc "$idx" 0 -gt - 2>/dev/null | mrstats - -output mean 2>/dev/null | first_num_or_zero) || mean=0
    cnt=$(mrcalc "$idx" 0 -gt - 2>/dev/null | mrstats - -output count 2>/dev/null | first_num_or_zero) || cnt=0
    sum_from_mean_count "$mean" "$cnt" | awk '{printf "%d", int($1+0.5)}'
  fi
}

count_pos_neg() {
  local D="$1"
  local MASK="$2"

  local meanp cntp meann cntn n_pos n_neg

  meanp=$(mrcalc "$D" 0 -gt "$MASK" 0 -gt -mult -mult - 2>/dev/null | mrstats - -output mean 2>/dev/null | first_num_or_zero) || meanp=0
  cntp=$(mrcalc "$D" 0 -gt "$MASK" 0 -gt -mult -mult - 2>/dev/null | mrstats - -output count 2>/dev/null | first_num_or_zero) || cntp=0
  n_pos=$(sum_from_mean_count "$meanp" "$cntp" | awk '{printf "%d", int($1+0.5)}')

  meann=$(mrcalc "$D" 0 -lt "$MASK" 0 -gt -mult -mult - 2>/dev/null | mrstats - -output mean 2>/dev/null | first_num_or_zero) || meann=0
  cntn=$(mrcalc "$D" 0 -lt "$MASK" 0 -gt -mult -mult - 2>/dev/null | mrstats - -output count 2>/dev/null | first_num_or_zero) || cntn=0
  n_neg=$(sum_from_mean_count "$meann" "$cntn" | awk '{printf "%d", int($1+0.5)}')

  echo "$n_pos $n_neg"
}

echo "=== PATH DEBUG ==="
echo "TEMPLATE_ROOT : ${TEMPLATE_ROOT}"
echo "TIMEPOINTS    : ${TIMEPOINTS[*]}"
echo "THR           : ${THR}"
echo "OUT_SUFFIX    : ${OUT_SUFFIX}"
echo "RES_DIRNAME   : ${RES_DIRNAME}"
echo "D_BASENAME    : ${D_BASENAME}"
echo "ABSD_BASENAME : ${ABSD_BASENAME}"
echo "OUT_BASENAME  : ${OUT_BASENAME}"
echo "=================="

for TP in "${TIMEPOINTS[@]}"; do
  BASE="${TEMPLATE_ROOT}/${TP}/template_space/fod_template/${REL_JHU_FD_DIR}"
  OUTDIR="${TEMPLATE_ROOT}/${TP}/template_space/fod_template/JHU_space"
  OUTCSV="${OUTDIR}/${OUT_BASENAME}"

  mkdir -p "$OUTDIR"
  hdr > "$OUTCSV"

  echo
  echo "=================================================="
  echo "TP:   ${TP}"
  echo "BASE: ${BASE}"
  echo "OUT:  ${OUTCSV}"
  echo "--------------------------------------------------"

  if [[ ! -d "$BASE" ]]; then
    echo "⛔ Missing base directory: $BASE"
    continue
  fi

  shopt -s nullglob
  ROI_DIRS=("$BASE"/*)

  if [[ ${#ROI_DIRS[@]} -eq 0 ]]; then
    echo "⛔ No ROI folders under: $BASE"
    continue
  fi

  i=0

  for R in "${ROI_DIRS[@]}"; do
    [[ -d "$R" ]] || continue

    ROI="$(basename "$R")"
    RES="${R}/${RES_DIRNAME}"

    if [[ ! -d "$RES" ]]; then
      echo "⏭️  ${ROI}: missing ${RES_DIRNAME}"
      continue
    fi

    IDX="${RES}/index.mif"
    D="${RES}/${D_BASENAME}"
    ABSD="${RES}/${ABSD_BASENAME}"

    MASK=""

    for cand in \
      "${RES}/group_absd_gt${THR_SHORT}${OUT_SUFFIX}.mif" \
      "${RES}/group_absd_gt${THR_TAG}${OUT_SUFFIX}.mif" \
      "${RES}/group_absd_gt${THR}${OUT_SUFFIX}.mif" \
      "${RES}/group_absd_gt${THR_SHORT}.mif" \
      "${RES}/group_absd_gt${THR_TAG}.mif" \
      "${RES}/group_absd_gt${THR}.mif"
    do
      if [[ -f "$cand" ]]; then
        MASK="$cand"
        break
      fi
    done

    if [[ ! -f "$IDX" ]]; then
      echo "⏭️  ${ROI}: missing index.mif in ${RES}"
      continue
    fi

    if [[ ! -f "$D" ]]; then
      echo "⏭️  ${ROI}: missing ${D_BASENAME} in ${RES}"
      continue
    fi

    if [[ ! -f "$ABSD" ]]; then
      echo "⏭️  ${ROI}: missing ${ABSD_BASENAME} in ${RES}"
      continue
    fi

    if [[ -z "$MASK" ]]; then
      echo "⏭️  ${ROI}: missing suprathreshold mask group_absd_gt*${OUT_SUFFIX}.mif in ${RES}"
      continue
    fi

    i=$((i + 1))
    echo "▶ ROI #${i}: ${ROI}"

    n_total="$(count_total_fixels "$IDX")"
    n_gt="$(count_mask_fixels "$MASK")"

    if [[ "$n_total" -eq 0 ]]; then
      frac_gt="0"
    else
      frac_gt="$(awk -v a="$n_gt" -v b="$n_total" 'BEGIN{printf "%.8f", (b>0)?a/b:0}')"
    fi

    if [[ "$n_gt" -eq 0 ]]; then
      mean_d="nan"
      median_d="nan"
      sd_d="nan"
      min_d="nan"
      max_d="nan"
      mean_abs="nan"
      sum_abs="nan"
      weighted_excess="nan"
      weighted_focality="nan"
      n_pos=0
      n_neg=0
      frac_pos="0"
      frac_neg="0"
    else
      read -r n_pos n_neg <<<"$(count_pos_neg "$D" "$MASK")"

      frac_pos="$(awk -v a="$n_pos" -v b="$n_gt" 'BEGIN{printf "%.8f", (b>0)?a/b:0}')"
      frac_neg="$(awk -v a="$n_neg" -v b="$n_gt" 'BEGIN{printf "%.8f", (b>0)?a/b:0}')"

      mean_d="$(mrstats "$D" -mask "$MASK" -output mean 2>/dev/null | first_float_or_nan || echo nan)"
      median_d="$(mrstats "$D" -mask "$MASK" -output median 2>/dev/null | first_float_or_nan || echo nan)"
      sd_d="$(mrstats "$D" -mask "$MASK" -output std 2>/dev/null | first_float_or_nan || echo nan)"
      min_d="$(mrstats "$D" -mask "$MASK" -output min 2>/dev/null | first_float_or_nan || echo nan)"
      max_d="$(mrstats "$D" -mask "$MASK" -output max 2>/dev/null | first_float_or_nan || echo nan)"

      mean_abs="$(mrstats "$ABSD" -mask "$MASK" -output mean 2>/dev/null | first_float_or_nan || echo nan)"

      sum_abs="$(awk -v m="$mean_abs" -v n="$n_gt" 'BEGIN{if(m=="nan"){print "nan"} else {printf "%.8f", m*n}}')"

      weighted_excess="$(awk -v s="$sum_abs" -v t="$THR" -v n="$n_gt" 'BEGIN{if(s=="nan"){print "nan"} else {printf "%.8f", s - t*n}}')"

      weighted_focality="$(awk -v e="$weighted_excess" -v nt="$n_total" 'BEGIN{if(e=="nan"){print "nan"} else {printf "%.8f", (nt>0)?e/nt:0}}')"
    fi

    echo "${ROI},FD,${n_total},${n_gt},${frac_gt},${mean_d},${median_d},${sd_d},${min_d},${max_d},${mean_abs},${sum_abs},${weighted_excess},${weighted_focality},${n_pos},${n_neg},${frac_pos},${frac_neg}" >> "$OUTCSV"
  done

  shopt -u nullglob

  echo "✅ Wrote ${i} ROIs → ${OUTCSV}"
done

echo
echo "✅ All done."
echo "FD summary CSVs written as: ${OUT_BASENAME}"
