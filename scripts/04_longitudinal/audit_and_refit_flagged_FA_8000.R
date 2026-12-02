#!/usr/bin/env Rscript
# Audit all 43 original whole-ROI FA brms fits, then refit ONLY models failing
# R-hat <= 1.01, bulk/tail ESS >=400, zero divergences and zero tree-depth hits.
# Original fits, summary tables and plots are never modified.
# Run: BRMS_CHAINS=4 BRMS_ITER=8000 BRMS_WARMUP=2000 BRMS_CORES=4 \
#      Rscript audit_and_refit_flagged_FA_8000.R
# Optional: Rscript audit_and_refit_flagged_FA_8000.R --audit-only

suppressPackageStartupMessages({
  library(brms)
  library(posterior)
})

root <- '/path/to/mTBI_Trondheim'
base <- file.path(root, 'longitudinal_wholeROI_reanalysis', 'FA')
original_models <- file.path(base, 'models')
out <- file.path(base, 'refit_8000')
out_models <- file.path(out, 'models')
out_tables <- file.path(out, 'tables')
dir.create(out_models, showWarnings=FALSE, recursive=TRUE)
dir.create(out_tables, showWarnings=FALSE, recursive=TRUE)

args <- commandArgs(trailingOnly=TRUE)
if (length(args)>1 || (length(args)==1 && args[[1]]!='--audit-only')) {
  stop('Only permitted option: --audit-only')
}
audit_only <- length(args)==1
getint <- function(name, fallback) {
  x <- suppressWarnings(as.integer(Sys.getenv(name, unset=as.character(fallback))))
  if (!is.finite(x) || x < 1) stop('Invalid ',name)
  x
}
chains <- getint('BRMS_CHAINS',4L)
iter <- getint('BRMS_ITER',8000L)
warmup <- getint('BRMS_WARMUP',2000L)
cores <- getint('BRMS_CORES',4L)
seed <- 2028L
if (chains!=4L || iter!=8000L || warmup!=2000L || cores>chains) {
  stop('Required settings: chains=4 iter=8000 warmup=2000 cores<=4')
}
options(mc.cores=cores)

file_regex <- '^brms_fa_(.+)_fullpanel_MRupdate_no1158_agefix\\.rds$'
model_files <- sort(list.files(original_models, pattern=file_regex, full.names=TRUE))
cat('=== FA ORIGINAL MODEL AUDIT ===\n')
cat('Original models found:',length(model_files),'\n')
if (length(model_files)!=43L) stop('Expected exactly 43 original FA models')

param_class <- function(v) {
  if (grepl('^r_subject_id|^z_1',v)) return('Participant random effect')
  if (grepl('^b_|^Intercept$',v)) return('Fixed effect')
  if (grepl('^sd_',v)) return('Random-effect SD')
  if (v=='sigma') return('Residual SD')
  return('Other')
}

# Scan full saved posterior without modifying the source model.
assess <- function(fit, roi, label, detailed_file=NULL) {
  draws <- posterior::as_draws_array(fit)
  stats <- as.data.frame(posterior::summarise_draws(
    draws,'rhat','ess_bulk','ess_tail'))
  stats$parameter_type <- vapply(stats$variable,param_class,character(1))
  stats$flagged <- !is.finite(stats$rhat) | !is.finite(stats$ess_bulk) |
    !is.finite(stats$ess_tail) | stats$rhat>1.01 |
    stats$ess_bulk<400 | stats$ess_tail<400
  stats$tract <- roi
  stats$fit_version <- label
  np <- tryCatch(brms::nuts_params(fit),error=function(e) NULL)
  div <- NA_integer_; trees <- NA_integer_
  if (!is.null(np) && all(c('Parameter','Value') %in% names(np))) {
    div <- sum(np$Parameter=='divergent__' & np$Value==1,na.rm=TRUE)
    trees <- sum(np$Parameter=='treedepth__' & np$Value>=13,na.rm=TRUE)
  }
  p03 <- 'b_group_fControl:timepoint_ftp03'
  p12 <- 'b_group_fControl:timepoint_ftp12'
  if (!all(c(p03,p12) %in% posterior::variables(draws))) {
    stop('Missing expected group x time coefficients for ',roi)
  }
  a <- draws[,,p03,drop=TRUE]; b <- draws[,,p12,drop=TRUE]
  cdraws <- array(c(a,b,b-a),dim=c(dim(draws)[1],dim(draws)[2],3L),
                  dimnames=list(NULL,NULL,c('DID_03-00','DID_12-00','DID_12-03')))
  contrast <- as.data.frame(posterior::summarise_draws(
    posterior::as_draws_array(cdraws), 'mean','sd','rhat','ess_bulk','ess_tail'))
  contrast$tract <- roi; contrast$fit_version <- label
  status <- if (!any(stats$flagged) && !is.na(div) && div==0L &&
                !is.na(trees) && trees==0L) 'PASS' else 'REVIEW'
  summary <- data.frame(tract=roi,fit_version=label,
    max_rhat=max(stats$rhat,na.rm=TRUE),
    min_ess_bulk=min(stats$ess_bulk,na.rm=TRUE),
    min_ess_tail=min(stats$ess_tail,na.rm=TRUE),
    flagged_parameters=sum(stats$flagged),divergences=div,tree_hits=trees,
    status=status)
  if (!is.null(detailed_file)) write.csv(stats,detailed_file,row.names=FALSE)
  list(summary=summary, flagged=stats[stats$flagged,,drop=FALSE],contrast=contrast)
}

original_rows <- list(); original_flagged <- list()
for (i in seq_along(model_files)) {
  f <- model_files[[i]]
  roi <- sub(file_regex,'\\1',basename(f))
  cat(sprintf('[ORIGINAL %02d/43] %s ... ',i,roi)); flush.console()
  fit <- readRDS(f)
  if (!inherits(fit,'brmsfit')) stop('Not brmsfit: ',f)
  expected <- c('subject_id','group_f','timepoint_f','age_model_z',
                'age2_model_z','sex_binary','MR_update','FA_mean')
  if (!all(expected %in% colnames(fit$data))) stop('Incorrect data columns: ',f)
  if (nrow(fit$data)!=530L) stop('Unexpected observation count: ',f)
  a <- assess(fit,roi,'original')
  original_rows[[roi]] <- a$summary
  original_flagged[[roi]] <- a$flagged
  cat(a$summary$status,'; Rhat=',round(a$summary$max_rhat,5),
      '; flagged=',a$summary$flagged_parameters,'\n',sep='')
  write.csv(do.call(rbind,original_rows),
            file.path(out_tables,'FA_original_all_parameter_ROI_audit.csv'),row.names=FALSE)
  rm(fit,a); invisible(gc(verbose=FALSE))
}
orig <- do.call(rbind,original_rows)
flagged <- subset(orig,status=='REVIEW')$tract
bad <- do.call(rbind,original_flagged)
write.csv(bad,file.path(out_tables,'FA_original_flagged_parameters.csv'),row.names=FALSE)
cat('\n=== FA AUDIT RESULT ===\nFlagged ROIs: ',length(flagged),' / 43\n',sep='')
cat('ROIs: ',paste(flagged,collapse=', '),'\n',sep='')
if (nrow(bad)) {
  cat('\nFlagged parameter types:\n')
  print(as.data.frame(table(bad$parameter_type)),row.names=FALSE)
  cat('\nFlagged fixed effects and variance terms:\n')
  print(bad[bad$parameter_type %in% c('Fixed effect','Random-effect SD','Residual SD'),
            c('tract','variable','rhat','ess_bulk','ess_tail')],row.names=FALSE)
}
if (audit_only) {
  cat('\nAUDIT ONLY: no refitting performed.\n'); quit(save='no',status=0)
}

cat('\n=== FA TARGETED REFITS (8000/2000) ===\n')
refit_rows <- list()
for (i in seq_along(flagged)) {
  roi <- flagged[[i]]
  old <- file.path(original_models,paste0('brms_fa_',roi,
                    '_fullpanel_MRupdate_no1158_agefix.rds'))
  new_stub <- file.path(out_models,paste0('brms_fa_',roi,
                    '_fullpanel_MRupdate_no1158_agefix_refit8000'))
  newfile <- paste0(new_stub,'.rds')
  cat(sprintf('\n[REFIT %02d/%02d] %s\n',i,length(flagged),roi)); flush.console()
  original <- readRDS(old)
  if (file.exists(newfile)) {
    cat('  Existing saved refit found: validating, NOT overwriting.\n')
    fit <- readRDS(newfile)
  } else {
    fit <- update(original,chains=chains,iter=iter,warmup=warmup,
      seed=seed,cores=cores,
      control=list(adapt_delta=0.99,max_treedepth=13),
      save_pars=brms::save_pars(all=TRUE),
      file=new_stub,file_refit='always')
    if (!file.exists(newfile)) stop('Refit not saved: ',newfile)
  }
  if (!inherits(fit,'brmsfit') ||
      !isTRUE(all.equal(original$formula,fit$formula)) ||
      !isTRUE(all.equal(original$data,fit$data)) ||
      !isTRUE(all.equal(original$prior,fit$prior)) ||
      !identical(original$backend,fit$backend)) {
    stop('Scientific specification/data/backend mismatch: ',roi)
  }
  d <- posterior::as_draws_array(fit)
  if (dim(d)[1]!=iter-warmup || dim(d)[2]!=chains) {
    stop('Unexpected retained draws: ',roi)
  }
  a <- assess(fit,roi,'refit8000',
         file.path(out_tables,paste0('FA_',roi,'_refit8000_parameter_diagnostics.csv')))
  write.csv(a$contrast,file.path(out_tables,paste0('FA_',roi,
                              '_refit8000_interaction_diagnostics.csv')),row.names=FALSE)
  row <- a$summary
  row$chains <- dim(d)[2]; row$draws_per_chain <- dim(d)[1]
  row$iter <- iter; row$warmup <- warmup; row$model_file <- newfile
  refit_rows[[roi]] <- row
  write.csv(do.call(rbind,refit_rows),
            file.path(out_tables,'FA_refit8000_batch_summary.csv'),row.names=FALSE)
  cat('  ',row$status,'; max Rhat=',round(row$max_rhat,6),
      '; min bulk/tail ESS=',round(row$min_ess_bulk),'/',round(row$min_ess_tail),
      '; flagged=',row$flagged_parameters,
      '; divergences/tree hits=',row$divergences,'/',row$tree_hits,'\n',sep='')
  rm(original,fit,d,a); invisible(gc(verbose=FALSE))
}
cat('\n=== FA COMPLETE ===\n')
if (length(refit_rows)) {
  print(do.call(rbind,refit_rows)[,c('tract','max_rhat','min_ess_bulk',
       'min_ess_tail','flagged_parameters','status')],row.names=FALSE)
}
cat('\nOriginal model files, original tables, and figures NOT modified.\n')
cat('Final posterior contrast summaries and full-family BH-FDR remain to be regenerated.\n')
