#!/usr/bin/env Rscript
# Read-only whole-ROI Cohen's d extraction from the existing longitudinal model datasets.
# Uses the SAME complete-ROI observations used in the selected longitudinal brms models.
# Default d: (mean Control - mean TBI) / pooled within-group SD at each visit.
# Optional model-adjusted standardized group coefficient: --adjusted
# This adjusted coefficient / residual SD is NOT necessarily identical to any
# previously reported cross-sectional estimand; check the manuscript's definition.
args <- commandArgs(trailingOnly = TRUE)
get_opt <- function(flag, default) {
  ix <- match(flag, args)
  if (is.na(ix)) return(default)
  if (ix == length(args)) stop("Value required for ", flag)
  args[ix+1]
}
root <- get_opt("--root", "/path/to/mTBI_Trondheim")
out <- get_opt("--output", file.path(root,"longitudinal_wholeROI_reanalysis",
                                    "POSTREFIT_longitudinal_inference_2026",
                                    "WHOLE_ROI_CROSSSECTIONAL_D_387.csv"))
adjusted <- "--adjusted" %in% args
manifest <- file.path(root, "longitudinal_wholeROI_reanalysis",
                      "POSTREFIT_longitudinal_inference_2026", "selected_model_manifest.csv")
metrics <- data.frame(
 metric=c("FA","FWFA","FD"),
 prefix=c("brms_fa_","brms_FA_fwe_","brms_fd_"),
 response=c("FA_mean","FA_fwe_mean","FD_mean"),stringsAsFactors=FALSE)
tp_levels <- c("tp00","tp03","tp12")
stopifnot(file.exists(manifest))
man <- read.csv(manifest, stringsAsFactors=FALSE, check.names=FALSE)
cat("Manifest columns:", paste(names(man),collapse=", "), "\n")
stopifnot(all(c("metric","tract") %in% names(man)))
stopifnot(nrow(man)==129L, !anyDuplicated(man[,c("metric","tract")]))
res <- vector("list", 129L*3L)
k <- 0L
for (j in seq_len(nrow(man))) {
  m <- man$metric[j]; tr <- man$tract[j]
  mi <- match(m, metrics$metric)
  if (is.na(mi)) stop("Unexpected metric: ",m)
  # Original and refitted models have the same study observations; use original
  # files for extraction and fail on missing files rather than silently dropping.
  model <- file.path(root,"longitudinal_wholeROI_reanalysis",m,"models",
            paste0(metrics$prefix[mi],tr,
              "_fullpanel_MRupdate_no1158_agefix.rds"))
  if (!file.exists(model)) stop("Model file does not exist: ",model)
  fit <- readRDS(model)
  d <- fit$data
  rm(fit); gc(verbose=FALSE)
  ycol <- metrics$response[mi]
  required <- c(ycol,"subject_id","group_f","timepoint_f")
  if (!all(required %in% names(d))) stop("Missing required fields for ",m," ",tr,": ",
                                        paste(setdiff(required,names(d)),collapse=", "))
  d$group_f <- as.character(d$group_f)
  d$timepoint_f <- as.character(d$timepoint_f)
  if (!setequal(unique(d$group_f),c("TBI","Control"))) stop("Group coding mismatch ",m," ",tr)
  if (anyDuplicated(d[,c("subject_id","timepoint_f")])) stop("Duplicate subject-visit in ",m," ",tr)
  for (tp in tp_levels) {
    z <- d[d$timepoint_f==tp & !is.na(d[[ycol]]), ,drop=FALSE]
    a <- z[[ycol]][z$group_f=="Control"]
    b <- z[[ycol]][z$group_f=="TBI"]
    nc <- length(a); nt <- length(b)
    if (nc < 2L || nt < 2L) stop("Insufficient observations ",m," ",tr," ",tp)
    pool <- sqrt(((nc-1)*stats::var(a)+(nt-1)*stats::var(b))/(nc+nt-2))
    if (!is.finite(pool) || pool<=0) stop("Invalid pooled SD ",m," ",tr," ",tp)
    # Conventional raw-value Cohen's d, Control minus TBI
    eff <- (mean(a)-mean(b))/pool
    adjusted_d <- NA_real_
    if (adjusted) {
      covs <- c("age_model_z","age2_model_z","sex_binary","MR_update")
      if (!all(covs %in% names(z))) stop("Missing adjustment fields in ",m," ",tr," ",tp)
      z$group_f <- factor(z$group_f,levels=c("TBI","Control"))
      # Independent cross-sectional adjusted regression (not the longitudinal posterior)
      f <- as.formula(paste(ycol,"~ group_f +",paste(covs,collapse=" + ")))
      lmfit <- lm(f,data=z)
      if (lmfit$rank < length(coef(lmfit))) stop("Rank-deficient adjusted fit ",m," ",tr," ",tp)
      adjusted_d <- unname(coef(lmfit)["group_fControl"]/summary(lmfit)$sigma)
    }
    k <- k+1L
    res[[k]] <- data.frame(metric=m,tract=tr,timepoint=tp,d=eff,
                           adjusted_group_beta_over_residual_sd=adjusted_d,
                           n_control=nc,n_TBI=nt,
                           mean_control=mean(a),mean_TBI=mean(b),
                           pooled_sd=pool,stringsAsFactors=FALSE)
  }
  cat(sprintf("[%s %02d] %s\n",m,j,tr))
}
final <- do.call(rbind,res)
stopifnot(nrow(final)==387L,
  !anyDuplicated(final[,c("metric","tract","timepoint")]),
  all(is.finite(final$d)))
dir.create(dirname(out),recursive=TRUE,showWarnings=FALSE)
write.csv(final,out,row.names=FALSE,na="")
cat("\n=== COUNTS AND GROUP SIZES ===\n")
print(aggregate(cbind(n_control,n_TBI)~metric+timepoint,final,
                function(v) paste(sort(unique(v)),collapse=",")))
cat("\nWROTE: ",out,"\n",sep="")
cat("Selection column is 'd' (raw-value, whole-ROI pooled-SD Cohen d).\n")
cat("If manuscript requires covariate-adjusted effect sizes, inspect the optional adjusted column\n")
cat("and ensure its estimand matches the planned definition before selecting ROIs.\n")
