#!/usr/bin/env Rscript
# Read-only follow-up audit of the 16 models that remained REVIEW after 8000/2000 refits.
# No refitting, no BH-FDR calculation, no modification of original model files.
suppressPackageStartupMessages({
  library(brms)
  library(posterior)
})

root <- "/path/to/mTBI_Trondheim"
args <- commandArgs(trailingOnly=TRUE)
if (length(args) == 2L && args[1] == "--root") {
  root <- args[2]
} else if (length(args) != 0L) {
  stop("Usage: Rscript audit_remaining_16_longitudinal_FIXED2.R [--root PATH]")
}
analysis <- file.path(root, "longitudinal_wholeROI_reanalysis")
out <- file.path(analysis,"FINAL_validated_longitudinal_2026","remaining_16_audit")
dir.create(out,recursive=TRUE,showWarnings=FALSE)

targets <- list(
  FA=c("ACR_l","body_CC","Cingulum_cingulate_gyrus_r","Fx",
       "genu_CC","PCR_l","PCR_r","SCR_r","SLF_l","SLF_r",
       "splenium_CC","UF_r"),
  FD=c("Fx","PTR_l","PTR_r","splenium_CC")
)
prefixes <- c(FA="brms_fa_",FD="brms_fd_")
suffix <- "_fullpanel_MRupdate_no1158_agefix_refit8000.rds"
p03 <- "b_group_fControl:timepoint_ftp03"
p12 <- "b_group_fControl:timepoint_ftp12"
t03 <- "b_timepoint_ftp03"
t12 <- "b_timepoint_ftp12"

is_bad <- function(s) {
  !is.finite(s$rhat) | !is.finite(s$ess_bulk) | !is.finite(s$ess_tail) |
    s$rhat>1.01 | s$ess_bulk<400 | s$ess_tail<400
}
classify <- function(x) {
  if (grepl("^r_subject_id\\[",x)) return("Participant random intercept")
  if (grepl("^b_group_fControl:timepoint_f",x)) return("Group-time interaction")
  if (grepl("^b_timepoint_f",x)) return("Timepoint fixed effect")
  if (grepl("^b_MR_update",x)) return("MR_update fixed effect")
  if (grepl("^b_",x) || x=="Intercept") return("Other fixed effect/intercept")
  if (grepl("^sd_",x)) return("Random-intercept SD")
  if (x=="sigma") return("Residual SD")
  if (grepl("^lp__|^lprior",x)) return("Auxiliary")
  return("Other")
}
summarize_derived <- function(arr,names) {
  stopifnot(length(dim(arr))==3L,dim(arr)[3]==length(names))
  dimnames(arr)[[3]] <- names
  s <- as.data.frame(posterior::summarise_draws(
    posterior::as_draws_array(arr),"rhat","ess_bulk","ess_tail"
  ))
  s$flagged <- is_bad(s)
  s
}
model_records <- list()
flagged_records <- list()
derived_records <- list()
for(metric in names(targets)) {
  for(roi in targets[[metric]]) {
    file <- file.path(analysis,metric,"refit_8000","models",
      paste0(prefixes[[metric]],roi,suffix))
    if(!file.exists(file)) stop("Missing refit: ",file)
    fit <- readRDS(file)
    draws <- posterior::as_draws_array(fit)
    v <- posterior::variables(draws)
    required <- c(p03,p12,t03,t12)
    if(!all(required %in% v)) {
      stop("Missing required timepoint coefficients for ",metric," ",roi,
           ": ",paste(setdiff(required,v),collapse=", "))
    }
    ns <- dim(draws)[1]; nc <- dim(draws)[2]
    stopifnot(ns==6000L,nc==4L)
    all_s <- as.data.frame(posterior::summarise_draws(
      draws,"rhat","ess_bulk","ess_tail"))
    bad <- all_s[is_bad(all_s),,drop=FALSE]
    bad$parameter_type <- vapply(bad$variable,classify,character(1))
    bad$metric <- rep(metric,nrow(bad))
    bad$tract <- rep(roi,nrow(bad))
    if(nrow(bad)) flagged_records[[length(flagged_records)+1L]] <- bad
    model_records[[length(model_records)+1L]] <- data.frame(
      metric=metric,tract=roi,flagged_parameters=nrow(bad),
      max_rhat=max(all_s$rhat,na.rm=TRUE),
      min_bulk_ESS=min(all_s$ess_bulk,na.rm=TRUE),
      min_tail_ESS=min(all_s$ess_tail,na.rm=TRUE))

    # Retain iteration and chain structure to calculate R-hat/ESS correctly.
    a <- draws[,,t03,drop=TRUE]
    b <- draws[,,t12,drop=TRUE]
    c <- draws[,,p03,drop=TRUE]
    d <- draws[,,p12,drop=TRUE]
    # Within-group change = timepoint effects, holding covariates constant.
    terms <- list(
      "mTBI_03-00"=a,
      "mTBI_12-03"=b-a,
      "mTBI_12-00"=b,
      "Control_03-00"=a+c,
      "Control_12-03"=(b+d)-(a+c),
      "Control_12-00"=b+d,
      "DID_03-00"=c,
      "DID_12-03"=d-c,
      "DID_12-00"=d
    )
    arr <- array(NA_real_,dim=c(ns,nc,length(terms)),
                 dimnames=list(NULL,NULL,names(terms)))
    for(i in seq_along(terms)) arr[,,i] <- terms[[i]]
    ds <- summarize_derived(arr,names(terms))
    ds$metric <- metric; ds$tract <- roi
    derived_records[[length(derived_records)+1L]] <- ds
    cat(sprintf("[%s] %-29s flagged_model=%3d | contrast_flags=%d | max_contrast_Rhat=%.5f\n",
      metric,roi,nrow(bad),sum(ds$flagged),max(ds$rhat,na.rm=TRUE)))
    rm(fit,draws,arr,all_s)
    invisible(gc(verbose=FALSE))
  }
}

models <- do.call(rbind,model_records)
flagged <- if(length(flagged_records)) do.call(rbind,flagged_records) else data.frame()
derived <- do.call(rbind,derived_records)
write.csv(models,file.path(out,"remaining_16_model_overview.csv"),row.names=FALSE)
write.csv(flagged,file.path(out,"remaining_16_flagged_parameters.csv"),row.names=FALSE)
write.csv(derived,file.path(out,"remaining_16_longitudinal_contrast_diagnostics.csv"),row.names=FALSE)

cat("\n=== FLAGGED PARAMETERS BY TYPE ===\n")
if(nrow(flagged)) {
  print(as.data.frame(table(flagged$metric,flagged$parameter_type)),row.names=FALSE)
  cat("\n=== FLAGGED FIXED EFFECTS, VARIANCES, AUXILIARY ===\n")
  x <- flagged[flagged$parameter_type!="Participant random intercept",
               c("metric","tract","variable","parameter_type","rhat","ess_bulk","ess_tail")]
  if (nrow(x)) {
    print(x, row.names=FALSE)
  } else {
    cat("None\n")
  }
} else {
  cat("None\n")
}

cat("\n=== LONGITUDINAL CONTRAST SUMMARY ===\n")
print(aggregate(cbind(rhat,ess_bulk,ess_tail)~metric,
      data=derived,FUN=function(x) c(min=min(x),max=max(x))),row.names=FALSE)
cat("Contrasts checked:",nrow(derived),
    "; flagged:",sum(derived$flagged),"\n")
cat("\n=== ANY FLAGGED CONTRASTS ===\n")
if (any(derived$flagged)) {
  print(derived[derived$flagged, , drop=FALSE], row.names=FALSE)
} else {
  cat("None\n")
}
cat("\nOutput directory:",out,"\n")
cat("READ-ONLY AUDIT COMPLETED. No models were refitted or final FDR tables created.\n")
