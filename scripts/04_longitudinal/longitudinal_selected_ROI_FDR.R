#!/usr/bin/env Rscript
# READ ONLY: data-informed ROI selection, selected-family BH-FDR comparisons.
# Caution: selected-family BH q values are exploratory and may NOT control nominal FDR,
# because ROI selection and DID testing reuse observations. abs(mean(d)) is not
# guaranteed orthogonal to the interaction in an unbalanced dataset. Preserve full 43-ROI results as benchmark.
options(stringsAsFactors=FALSE)
args <- commandArgs(trailingOnly=TRUE)
root <- "/path/to/mTBI_Trondheim"
base <- file.path(root,"longitudinal_wholeROI_reanalysis","POSTREFIT_longitudinal_inference_2026")
d_path <- if(length(args)>=1) args[1] else file.path(base,"WHOLE_ROI_CROSSSECTIONAL_D_387.csv")
i_path <- if(length(args)>=2) args[2] else file.path(base,"PROVISIONAL_387_group_time_interactions_BHFDR.csv")
out <- if(length(args)>=3) args[3] else file.path(base,"SELECTED_ROI_FDR_EXPLORATORY")
if(!file.exists(d_path) || !file.exists(i_path)) {
  stop("Missing input CSV. Pass paths as arguments: Rscript longitudinal_selected_ROI_FDR.R WHOLE_ROI_CROSSSECTIONAL_D_387.csv PROVISIONAL_387_group_time_interactions_BHFDR.csv [OUTPUT_DIR]\nMissing: ", paste(c(d_path,i_path)[!file.exists(c(d_path,i_path))],collapse="; "))
}
d <- read.csv(d_path,check.names=FALSE)
x <- read.csv(i_path,check.names=FALSE)
require_cols <- function(a,fields,label) { missing <- setdiff(fields,names(a)); if(length(missing)) stop(label," missing: ",paste(missing,collapse=", ")) }
require_cols(d,c("metric","tract","timepoint","d"),"Cohen d")
require_cols(x,c("metric","tract","contrast","p_tail","q_BH","estimate","lower","upper"),"DID")
if(anyNA(d[,c("metric","tract","timepoint","d")]) || anyNA(x[,c("metric","tract","contrast","p_tail")])) stop("Missing core input values")
if(any(!is.finite(d$d)) || any(!is.finite(x$p_tail)) || any(x$p_tail<0 | x$p_tail>1)) stop("Invalid d or posterior-tail quantity")
if(anyDuplicated(d[,c("metric","tract","timepoint")]) || anyDuplicated(x[,c("metric","tract","contrast")])) stop("Duplicated metric/ROI/time keys")
metrics <- c("FA","FWFA","FD")
tps <- c("tp00","tp03","tp12")
contrasts <- c("DID_03-00","DID_12-03","DID_12-00")
if(!setequal(unique(d$metric),metrics) || !setequal(unique(x$metric),metrics) || !setequal(unique(d$timepoint),tps) || !setequal(unique(x$contrast),contrasts)) stop("Unexpected metric, timepoint or contrast coding")
if(nrow(d)!=387 || nrow(x)!=387) stop("Expected 387 rows in each input")
if(any(table(interaction(d$metric,d$timepoint,drop=TRUE)) != 43) || any(table(interaction(x$metric,x$contrast,drop=TRUE)) != 43)) stop("Each full family must contain 43 ROIs")
if(!setequal(unique(paste(d$metric,d$tract)),unique(paste(x$metric,x$tract)))) stop("ROI keys do not match between CSVs")
# Verify provided 43-ROI q values are identical to recomputed BH q values (small rounding tolerance)
x$recomputed_q43 <- ave(x$p_tail,interaction(x$metric,x$contrast,drop=TRUE),FUN=function(p) p.adjust(p,"BH"))
if(any(abs(x$recomputed_q43 - x$q_BH)>1e-7)) stop("Input q_BH inconsistent with p.adjust(p_tail, BH) for full 43-ROI families; do not proceed")
Dwide <- reshape(d[,c("metric","tract","timepoint","d")],idvar=c("metric","tract"),timevar="timepoint",direction="wide")
if(nrow(Dwide)!=129 || anyNA(Dwide)) stop("Bad wide cross-sectional d table")
Dwide$mean_abs_d <- rowMeans(abs(as.matrix(Dwide[,paste0("d.",tps)])))
Dwide$abs_mean_signed_d <- abs(rowMeans(as.matrix(Dwide[,paste0("d.",tps)])))
Dwide$selected_mean_abs <- Dwide$abs_mean_signed_d > 0.20
Dwide$selected_any_visit <- apply(abs(as.matrix(Dwide[,paste0("d.",tps)])) > 0.20,1,any)
for(tp in tps) Dwide[[paste0("selected_",tp)]] <- abs(Dwide[[paste0("d.",tp)]]) > 0.20
# Merge by two explicit identifiers; no ordering assumptions
all <- merge(x,Dwide,by=c("metric","tract"),all.x=TRUE,sort=FALSE)
if(nrow(all)!=387 || anyNA(all$abs_mean_signed_d)) stop("Merge failed")
all$selected_all <- TRUE
make_fam <- function(metric,contrast,selection_label,selected_col,sel_visit=NA_character_) {
  xx <- all[all$metric==metric & all$contrast==contrast,,drop=FALSE]
  ss <- xx[[selected_col]]
  xx <- xx[ss,,drop=FALSE]
  n <- nrow(xx)
  if(n>0) {
    xx$q_selected_exploratory <- p.adjust(xx$p_tail,"BH")
    xx$significant_selected_q05 <- xx$q_selected_exploratory < .05
    xx$selection <- selection_label
    xx$selection_visit <- sel_visit
    xx$family_n <- n
    xx$significant_original_43ROI_q05 <- xx$q_BH < .05
  }
  sum <- data.frame(metric=metric,contrast=contrast,selection=selection_label,
                    selection_visit=sel_visit,n_ROIs=n,
                    n_sig_selected_exploratory=if(n) sum(xx$significant_selected_q05) else 0L,
                    n_sig_original_43ROI=if(n) sum(xx$significant_original_43ROI_q05) else 0L,
                    min_q_selected_exploratory=if(n) min(xx$q_selected_exploratory) else NA_real_,
                    min_original_q43_among_selected=if(n) min(xx$q_BH) else NA_real_)
  list(detail=xx,summary=sum)
}
res <- list(); idx <- 0L
for(m in metrics) for(ct in contrasts) {
  # 3 per-timepoint selection/FDR families for EACH longitudinal contrast = 27 families.
  for(tp in tps) { idx<-idx+1L; res[[idx]] <- make_fam(m,ct,"visit_specific",paste0("selected_",tp),tp) }
  idx<-idx+1L; res[[idx]] <- make_fam(m,ct,"absolute_mean_signed_d","selected_mean_abs")
  idx<-idx+1L; res[[idx]] <- make_fam(m,ct,"full_43_ROI","selected_all")
}
details <- Filter(function(z) nrow(z)>0,lapply(res,`[[`,"detail"))
long <- if(length(details)) do.call(rbind,details) else data.frame()
summary <- do.call(rbind,lapply(res,`[[`,"summary"))
dir.create(out,recursive=TRUE,showWarnings=FALSE)
write.csv(Dwide,file.path(out,"ROI_selection_flags_wholeROI_d.csv"),row.names=FALSE)
write.csv(all,file.path(out,"all_387_original_43ROI_results_and_selection.csv"),row.names=FALSE)
write.csv(long,file.path(out,"selected_family_all_results_EXPLORATORY.csv"),row.names=FALSE)
write.csv(summary,file.path(out,"family_summary_EXPLORATORY.csv"),row.names=FALSE)
write.csv(long[!is.na(long$significant_selected_q05) & long$significant_selected_q05,
                 c("metric","tract","contrast","selection","selection_visit","family_n","estimate","lower","upper","p_tail","q_selected_exploratory","q_BH")],
          file.path(out,"selected_family_significant_EXPLORATORY.csv"),row.names=FALSE)
cat("\n=== SELECTED FAMILY SUMMARY ===\n")
print(summary,row.names=FALSE,digits=5)
cat("\n=== EXPLORATORY SELECTED-FAMILY q < 0.05 ===\n")
w <- long[!is.na(long$significant_selected_q05) & long$significant_selected_q05,]
if(nrow(w)) print(w[,c("metric","tract","contrast","selection","selection_visit","family_n","estimate","q_selected_exploratory","q_BH")],row.names=FALSE,digits=5) else cat("None\n")
cat("\n=== ORIGINAL FULL 43-ROI FDR RESULTS (UNALTERED) ===\n")
print(summary[summary$selection=="full_43_ROI",c("metric","contrast","n_ROIs","n_sig_selected_exploratory","min_q_selected_exploratory")],row.names=FALSE,digits=5)
cat("\nOutputs saved to: ",out,"\n",sep="")
cat("CAUTION: selected-family BH q-values may not have nominal FDR control when\n",
    "the ROI selection reuses group differences from the same participants.\n",
    "Absolute mean signed d is not guaranteed independent of longitudinal interactions.\n",
    "These are exploratory selection-conditioned results, not established confirmatory q-values.\n",sep="")
