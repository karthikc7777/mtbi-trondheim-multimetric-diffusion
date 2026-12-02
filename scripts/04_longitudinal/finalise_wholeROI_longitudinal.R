#!/usr/bin/env Rscript
# FINAL whole-ROI longitudinal posterior audit and BH-FDR assembly.
# Reads all 43 original models per metric; substitutes a saved 8000/2000 refit
# for EVERY originally flagged ROI, and validates all 129 selected models.
# No model is refitted. Existing model folders, original tables and plots are
# never modified. Stops without writing FINAL tables if diagnostics fail.
# Run: Rscript finalise_wholeROI_longitudinal_2026.R

suppressPackageStartupMessages({
  library(brms)
  library(posterior)
})

args <- commandArgs(trailingOnly = TRUE)
root_default <- '/path/to/mTBI_Trondheim'
root <- if (length(args) == 0L) root_default else if (length(args) == 2L && args[1] == '--root') args[2] else stop('Usage: Rscript finalise_wholeROI_longitudinal_2026.R [--root /path/to/mTBI_Trondheim]')
analysis <- file.path(root, 'longitudinal_wholeROI_reanalysis')
out <- file.path(analysis, 'FINAL_validated_longitudinal_2026')
dir.create(out, recursive = TRUE, showWarnings = FALSE)

specs <- list(
  FA = list(prefix = 'brms_fa_', response = 'FA_mean'),
  FWFA = list(prefix = 'brms_FA_fwe_', response = 'FA_fwe_mean'),
  FD = list(prefix = 'brms_fd_', response = 'FD_mean')
)
suffix <- '_fullpanel_MRupdate_no1158_agefix'
intervals <- c('DID_03-00','DID_12-03','DID_12-00')
p03 <- 'b_group_fControl:timepoint_ftp03'
p12 <- 'b_group_fControl:timepoint_ftp12'
max_treedepth <- 13L

# brms::update may change only the descriptive data_name attribute.
# Ignore that single metadata field, but preserve every other data attribute
# and require the model data, formula, priors, and backend to match.
same_model_data <- function(a, b) {
  attr(a, 'data_name') <- NULL
  attr(b, 'data_name') <- NULL
  isTRUE(all.equal(a, b, check.attributes=TRUE))
}

is_bad <- function(s) {
  !is.finite(s$rhat) | !is.finite(s$ess_bulk) | !is.finite(s$ess_tail) |
    s$rhat > 1.01 | s$ess_bulk < 400 | s$ess_tail < 400
}

assess <- function(fit, file, metric, roi, version) {
  stopifnot(inherits(fit, 'brmsfit'))
  if (!all(c('subject_id', 'group_f', 'timepoint_f', 'MR_update', specs[[metric]]$response) %in% names(fit$data))) {
    stop('Unexpected saved model data: ',file)
  }
  if (nrow(fit$data) != 530L || length(unique(fit$data$subject_id)) != 231L) {
    stop('Unexpected cohort size for ',metric,' ',roi,'; verify saved fit provenance')
  }
  if ('1158' %in% as.character(fit$data$subject_id)) stop('Excluded subject 1158 found: ',file)
  draws <- posterior::as_draws_array(fit)
  n_per_chain <- dim(draws)[1]; chains <- dim(draws)[2]
  expected_draws <- if (version == 'refit8000') 6000L else 3000L
  if (chains != 4L || n_per_chain != expected_draws) {
    stop('Unexpected number of chains/draws in ',file)
  }
  if (!all(c(p03,p12) %in% posterior::variables(draws))) stop('Missing group*time coefficients: ',file)
  s <- as.data.frame(posterior::summarise_draws(draws,'rhat','ess_bulk','ess_tail'))
  flagged <- is_bad(s)
  np <- tryCatch(brms::nuts_params(fit), error=function(e) NULL)
  divergences <- NA_integer_; tree_hits <- NA_integer_
  if (!is.null(np) && all(c('Parameter','Value') %in% names(np))) {
    divergences <- sum(np$Parameter=='divergent__' & np$Value==1, na.rm=TRUE)
    tree_hits <- sum(np$Parameter=='treedepth__' & np$Value>=max_treedepth, na.rm=TRUE)
  }
  pass <- !any(flagged) && is.finite(divergences) && divergences == 0L &&
    is.finite(tree_hits) && tree_hits == 0L
  diagnostics <- data.frame(metric=metric,tract=roi,version=version,
    model_file=file,chains=chains,draws_per_chain=n_per_chain,
    max_rhat=max(s$rhat,na.rm=TRUE),min_ess_bulk=min(s$ess_bulk,na.rm=TRUE),
    min_ess_tail=min(s$ess_tail,na.rm=TRUE),flagged_parameters=sum(flagged),
    divergences=divergences,tree_hits=tree_hits,
    status=if (pass) 'PASS' else 'REVIEW')
  bad_params <- s[flagged,,drop=FALSE]
  # A zero-row diagnostics table cannot accept a length-one assignment.
  # rep(..., nrow()) preserves an empty table without dropping column types.
  bad_params$metric <- rep(metric, nrow(bad_params))
  bad_params$tract <- rep(roi, nrow(bad_params))
  bad_params$version <- rep(version, nrow(bad_params))

  d03 <- as.vector(draws[,,p03,drop=TRUE])
  d12 <- as.vector(draws[,,p12,drop=TRUE])
  d <- list(d03,d12-d03,d12)
  contrasts <- do.call(rbind,lapply(seq_along(intervals),function(j){
    x <- d[[j]]
    ci <- unname(quantile(x,c(.025,.975),names=FALSE))
    pg <- mean(x>0); pl <- mean(x<0)
    data.frame(metric=metric,tract=roi,contrast=intervals[j],
      estimate=mean(x),posterior_median=median(x),lower=ci[1],upper=ci[2],
      ci_excludes_zero=(ci[1]>0 || ci[2]<0),
      posterior_prob_gt0=pg,posterior_prob_lt0=pl,
      posterior_prob_direction=max(pg,pl),
      p_tail_raw=min(1,2*min(pg,pl)),posterior_draws=length(x),
      version=version,model_file=file)
  }))
  # Contrast diagnostic for the derived 3-12 contrast is done on chain-preserving arrays.
  a <- draws[,,p03,drop=TRUE]; b <- draws[,,p12,drop=TRUE]
  contrast_array <- array(c(a,b-a,b),dim=c(n_per_chain,chains,3L),
    dimnames=list(NULL,NULL,intervals))
  cs <- as.data.frame(posterior::summarise_draws(
    posterior::as_draws_array(contrast_array),'rhat','ess_bulk','ess_tail'))
  if (any(is_bad(cs))) stop('Interaction contrast failed diagnostic: ',metric,' ',roi)
  list(diagnostics=diagnostics,bad_params=bad_params,contrasts=contrasts)
}

all_diag <- list(); all_bad <- list(); all_contrasts <- list(); all_provenance <- list()
for (metric in names(specs)) {
  base <- file.path(analysis,metric)
  models <- file.path(base,'models')
  refit_dir <- file.path(base,'refit_8000','models')
  prefix <- specs[[metric]]$prefix
  regex <- paste0('^',prefix,'(.+)',suffix,'\\.rds$')
  originals <- sort(list.files(models,pattern=regex,full.names=TRUE))
  if (length(originals) != 43L) stop(metric,': expected 43 original models, got ',length(originals))
  metric_refits <- sort(list.files(refit_dir,pattern='\\.rds$',full.names=TRUE))
  expected_refits <- character()
  cat('\n=== ',metric,': original models=',length(originals),
      ', refits found=',length(metric_refits),' ===\n',sep='')

  for (i in seq_along(originals)) {
    oldfile <- originals[[i]]
    roi <- sub(regex,'\\1',basename(oldfile))
    oldfit <- readRDS(oldfile)
    old_result <- assess(oldfit,oldfile,metric,roi,'original')
    old_flag <- old_result$diagnostics$status != 'PASS'
    newfile <- file.path(refit_dir,paste0(prefix,roi,suffix,'_refit8000.rds'))
    if (old_flag) expected_refits <- c(expected_refits,normalizePath(newfile,mustWork=FALSE))
    if (old_flag && !file.exists(newfile)) {
      stop('Original flagged but refit missing: ',metric,' ',roi,'\nExpected: ',newfile)
    }
    if (old_flag) {
      newfit <- readRDS(newfile)
      if (!isTRUE(all.equal(oldfit$formula,newfit$formula)) ||
          !same_model_data(oldfit$data,newfit$data) ||
          !isTRUE(all.equal(oldfit$prior,newfit$prior)) ||
          !identical(oldfit$backend,newfit$backend)) {
        stop('Refit specification mismatch: ',metric,' ',roi)
      }
      chosen <- assess(newfit,newfile,metric,roi,'refit8000')
      rm(newfit)
    } else {
      chosen <- old_result
    }
    all_diag[[length(all_diag)+1L]] <- chosen$diagnostics
    if (nrow(chosen$bad_params)) all_bad[[length(all_bad)+1L]] <- chosen$bad_params
    all_contrasts[[length(all_contrasts)+1L]] <- chosen$contrasts
    all_provenance[[length(all_provenance)+1L]] <- data.frame(
      metric=metric,tract=roi,original_failed=old_flag,
      selected_version=chosen$diagnostics$version,
      selected_status=chosen$diagnostics$status,
      selected_file=chosen$diagnostics$model_file)
    cat(sprintf('[%s %02d/43] %-31s original=%-6s selected=%-9s status=%s (Rhat=%.5f; bulkESS=%.1f; tailESS=%.1f; flagged=%d; divergences=%d; treehits=%d)\n',
      metric,i,roi,if(old_flag)'REVIEW' else 'PASS',
      chosen$diagnostics$version,chosen$diagnostics$status,
      chosen$diagnostics$max_rhat,chosen$diagnostics$min_ess_bulk,
      chosen$diagnostics$min_ess_tail,chosen$diagnostics$flagged_parameters,
      chosen$diagnostics$divergences,chosen$diagnostics$tree_hits))
    rm(oldfit,old_result,chosen); invisible(gc(verbose=FALSE))
  }
  extras <- setdiff(normalizePath(metric_refits,mustWork=FALSE),expected_refits)
  if (length(extras)) stop(metric,' has unexpected refit files; manual review required:\n',paste(extras,collapse='\n'))
}

diag <- do.call(rbind,all_diag)
prov <- do.call(rbind,all_provenance)
contrasts <- do.call(rbind,all_contrasts)
bad <- if (length(all_bad)) do.call(rbind,all_bad) else data.frame()
# Always write audit for review, even if final validation does not pass.
write.csv(diag,file.path(out,'all_129_model_convergence_audit.csv'),row.names=FALSE)
write.csv(prov,file.path(out,'all_129_model_source_manifest.csv'),row.names=FALSE)
if (nrow(bad)) {
  write.csv(bad,file.path(out,'remaining_flagged_parameters.csv'),row.names=FALSE)
} else {
  unlink(file.path(out,'remaining_flagged_parameters.csv'))
}
cat('\n=== COMBINED MODEL CONVERGENCE ===\n')
print(aggregate(cbind(flagged_parameters,divergences,tree_hits) ~ metric,
                data=diag,FUN=sum),row.names=FALSE)
cat('Selected models:',nrow(diag),'; remaining REVIEW:',sum(diag$status!='PASS'),'\n')
if (nrow(diag)!=129L || nrow(contrasts)!=387L || any(diag$status!='PASS')) {
  stop('Final model audit FAILED: inspect audit CSVs. No final posterior/FDR tables written.')
}

# Finite posterior resolution: do not report literal p_tail=0.
# When zero posterior draws have the opposite sign, use a conservative
# resolution bound 2/(N+1) rather than treating numerical zero as exact evidence.
contrasts$p_tail <- ifelse(contrasts$p_tail_raw==0,
                          2/(contrasts$posterior_draws+1),contrasts$p_tail_raw)
contrasts$q <- NA_real_
for (metric in names(specs)) for (interval in intervals) {
  idx <- which(contrasts$metric==metric & contrasts$contrast==interval)
  if (length(idx)!=43L) stop('Incorrect BH family: ',metric,' ',interval)
  contrasts$q[idx] <- p.adjust(contrasts$p_tail[idx],method='BH')
}
contrasts$fdr_significant <- contrasts$q < 0.05
contrasts <- contrasts[order(match(contrasts$metric,names(specs)),
                             match(contrasts$contrast,intervals),contrasts$tract),]
summary <- aggregate(cbind(ci_excludes_zero,fdr_significant) ~ metric+contrast,
                     data=contrasts,FUN=sum)
minq <- aggregate(q ~ metric+contrast,data=contrasts,FUN=min)
summary <- merge(summary,minq,by=c('metric','contrast'))
summary <- summary[order(match(summary$metric,names(specs)),
                         match(summary$contrast,intervals)),]
names(summary)[names(summary)=='q'] <- 'minimum_q'
summary$n_tests <- 43L
summary <- summary[,c('metric','contrast','n_tests','ci_excludes_zero','fdr_significant','minimum_q')]
write.csv(contrasts,file.path(out,'FINAL_all_metrics_group_time_contrasts_BHFDR.csv'),row.names=FALSE)
write.csv(summary,file.path(out,'FINAL_BHFDR_counts_by_metric_interval.csv'),row.names=FALSE)
write.csv(contrasts[contrasts$fdr_significant,,drop=FALSE],
          file.path(out,'FINAL_BHFDR_significant_interactions.csv'),row.names=FALSE)
for (metric in names(specs)) {
  write.csv(contrasts[contrasts$metric==metric,,drop=FALSE],
            file.path(out,paste0('FINAL_',metric,'_group_time_contrasts_BHFDR.csv')),
            row.names=FALSE)
}
cat('\n=== FINAL BH-FDR RESULTS ===\n')
print(summary,row.names=FALSE)
cat('\n=== SIGNIFICANT CONTRASTS ===\n')
print(contrasts[contrasts$fdr_significant,
  c('metric','tract','contrast','estimate','lower','upper','p_tail','q'),drop=FALSE],row.names=FALSE)
cat('\nSUCCESS: all selected fits passed; results saved to:\n',out,'\n')
cat('NOTE: Credible intervals are equal-tailed 95% posterior quantiles.\n')
cat('NOTE: p_tail is a two-sided posterior-tail quantity, NOT a frequentist p-value.\n')
cat('NOTE: EMM, within-group change, Figures S2/S3, and Table S6 need separate regeneration.\n')
