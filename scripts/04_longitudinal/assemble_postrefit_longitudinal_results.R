#!/usr/bin/env Rscript
# Read-only posterior assembly from whole-ROI FA, FWFA, FD saved brms fits.
# Original model fails diagnostics -> select corresponding 8000-iteration refit.
# Model-wide warnings are NOT ignored: they are saved and output is PROVISIONAL.
# No model fitting and no changes to existing original models, plots or tables.
# All BH calculations are on 43 ROIs per (metric, temporal contrast).

suppressPackageStartupMessages({
  library(brms)
  library(posterior)
})

args <- commandArgs(trailingOnly=TRUE)
root <- '/path/to/mTBI_Trondheim'
if (length(args)==2L && args[1]=='--root') {
  root <- args[2]
} else if (length(args)!=0L) {
  stop('Usage: Rscript assemble_postrefit_longitudinal_results.R [--root PATH]')
}
analysis <- file.path(root,'longitudinal_wholeROI_reanalysis')
out <- file.path(analysis,'POSTREFIT_longitudinal_inference_2026')
dir.create(out,recursive=TRUE,showWarnings=FALSE)

specs <- list(FA='brms_fa_',FWFA='brms_FA_fwe_',FD='brms_fd_')
suffix <- '_fullpanel_MRupdate_no1158_agefix'
# Known refit numbers from the completed refit audit; this is a completeness safeguard.
expected_refit_n <- c(FA=32L,FWFA=8L,FD=16L)
expected_remaining_review <- c(FA=12L,FWFA=0L,FD=4L)
terms <- c(t03='b_timepoint_ftp03',t12='b_timepoint_ftp12',
           did03='b_group_fControl:timepoint_ftp03',
           did12='b_group_fControl:timepoint_ftp12')
contrasts <- c('DID_03-00','DID_12-03','DID_12-00',
               'mTBI_03-00','mTBI_12-03','mTBI_12-00',
               'Control_03-00','Control_12-03','Control_12-00')

is_bad <- function(s) {
  !is.finite(s$rhat) | !is.finite(s$ess_bulk) | !is.finite(s$ess_tail) |
    s$rhat > 1.01 | s$ess_bulk < 400 | s$ess_tail < 400
}
same_model_data <- function(a,b) {
  attr(a,'data_name') <- NULL; attr(b,'data_name') <- NULL
  isTRUE(all.equal(a,b,check.attributes=TRUE))
}

get_fit_diagnostics <- function(fit,metric,roi,version,path) {
  if (!inherits(fit,'brmsfit')) stop('Not a brms fit: ',path)
  d <- fit$data
  if (nrow(d)!=530L || length(unique(d$subject_id))!=231L ||
      '1158' %in% as.character(d$subject_id)) stop('Unexpected cohort: ',path)
  draws <- posterior::as_draws_array(fit)
  n <- dim(draws)[1]; chains <- dim(draws)[2]
  if (chains!=4L || n != (if (version=='refit8000') 6000L else 3000L))
    stop('Unexpected retained draw count: ',path)
  if (!all(unname(terms) %in% posterior::variables(draws)))
    stop('Missing model coefficients in ',path)
  s <- as.data.frame(posterior::summarise_draws(draws,'rhat','ess_bulk','ess_tail'))
  bad <- s[is_bad(s),,drop=FALSE]
  np <- brms::nuts_params(fit)
  if (!all(c('Parameter','Value') %in% names(np))) stop('Cannot verify sampler diagnostics: ',path)
  div <- sum(np$Parameter=='divergent__' & np$Value==1,na.rm=TRUE)
  depth <- sum(np$Parameter=='treedepth__' & np$Value>=13,na.rm=TRUE)
  if (!is.finite(div) || !is.finite(depth)) stop('Invalid sampler diagnostics: ',path)
  diag <- data.frame(metric=metric,tract=roi,version=version,model_file=path,
    chains=chains,draws_per_chain=n,max_rhat=max(s$rhat,na.rm=TRUE),
    min_bulk_ess=min(s$ess_bulk,na.rm=TRUE),min_tail_ess=min(s$ess_tail,na.rm=TRUE),
    flagged_parameters=nrow(bad),divergences=div,tree_hits=depth,
    status=if(nrow(bad)==0L && div==0 && depth==0) 'PASS' else 'REVIEW')
  if(nrow(bad)) {
    bad$metric <- rep(metric,nrow(bad));bad$tract <- rep(roi,nrow(bad))
    bad$version <- rep(version,nrow(bad))
  }
  list(diag=diag,bad=bad,draws=draws)
}

make_contrasts <- function(draws,metric,roi,version,path) {
  a <- draws[,,terms[['t03']],drop=TRUE]
  b <- draws[,,terms[['t12']],drop=TRUE]
  c <- draws[,,terms[['did03']],drop=TRUE]
  d <- draws[,,terms[['did12']],drop=TRUE]
  vals <- list(c,d-c,d,a,b-a,b,a+c,(b+d)-(a+c),b+d)
  n <- dim(draws)[1]; chains <- dim(draws)[2]
  arr <- array(NA_real_,dim=c(n,chains,length(vals)),
               dimnames=list(NULL,NULL,contrasts))
  for (j in seq_along(vals)) arr[,,j] <- vals[[j]]
  s <- as.data.frame(posterior::summarise_draws(
    posterior::as_draws_array(arr),'rhat','ess_bulk','ess_tail'))
  s$metric <- rep(metric,nrow(s)); s$tract <- rep(roi,nrow(s))
  s$flagged <- is_bad(s)
  if (any(s$flagged)) stop('A manuscript longitudinal contrast fails convergence: ',metric,' ',roi)
  result <- do.call(rbind,lapply(seq_along(vals),function(j){
    x <- as.vector(vals[[j]])
    ci <- unname(quantile(x,c(.025,.975)))
    up <- sum(x>0); down <- sum(x<0); N <- length(x)
    # Two-sided posterior-sign tail; resolution floor when no opposing draws.
    raw <- 2*min(up,down)/N
    corrected <- if(raw==0) 2/(N+1) else min(1,raw)
    data.frame(metric=metric,tract=roi,contrast=contrasts[[j]],
      estimate=mean(x),posterior_median=median(x),lower=ci[1],upper=ci[2],
      ci_excludes_zero=(ci[1]>0 || ci[2]<0),
      posterior_prob_gt0=up/N,posterior_prob_lt0=down/N,
      posterior_prob_direction=max(up,down)/N,
      p_tail_raw=raw,p_tail=corrected,posterior_draws=N,
      version=version,model_file=path)
  }))
  list(result=result,diagnostics=s)
}

selected_diag <- list(); flagged <- list(); source_manifest <- list()
posterior_results <- list(); contrast_diag <- list(); comparisons <- list()
for(metric in names(specs)) {
  base <- file.path(analysis,metric)
  prefix <- specs[[metric]]
  regex <- paste0('^',prefix,'(.+)',suffix,'\\.rds$')
  orig <- sort(list.files(file.path(base,'models'),pattern=regex,full.names=TRUE))
  if(length(orig)!=43L) stop(metric,': expected 43 originals, found ',length(orig))
  roi_names <- sub(regex,'\\1',basename(orig))
  if(length(unique(roi_names))!=43L) stop('Duplicate ROI names: ',metric)
  refit_dir <- file.path(base,'refit_8000','models')
  refit_files <- sort(list.files(refit_dir,pattern='\\.rds$',full.names=TRUE))
  cat(sprintf('\n=== %s: 43 originals; %d refits ===\n',metric,length(refit_files)))
  if(length(refit_files)!=expected_refit_n[[metric]])
    stop(metric,': expected ',expected_refit_n[[metric]],' refit files; found ',length(refit_files))
  used_refits <- character()
  for(i in seq_along(orig)) {
    roi <- roi_names[[i]]; oldpath <- orig[[i]]
    oldfit <- readRDS(oldpath)
    old <- get_fit_diagnostics(oldfit,metric,roi,'original',oldpath)
    old_c <- make_contrasts(old$draws,metric,roi,'original',oldpath)
    refitpath <- file.path(refit_dir,paste0(prefix,roi,suffix,'_refit8000.rds'))
    if(old$diag$status=='REVIEW') {
      if(!file.exists(refitpath)) stop('Required refit missing: ',refitpath)
      newfit <- readRDS(refitpath)
      if (!isTRUE(all.equal(oldfit$formula,newfit$formula)) ||
          !same_model_data(oldfit$data,newfit$data) ||
          !isTRUE(all.equal(oldfit$prior,newfit$prior)) ||
          !identical(oldfit$backend,newfit$backend))
        stop('Original/refit specification mismatch: ',metric,' ',roi)
      sel <- get_fit_diagnostics(newfit,metric,roi,'refit8000',refitpath)
      new_c <- make_contrasts(sel$draws,metric,roi,'refit8000',refitpath)
      used_refits <- c(used_refits,normalizePath(refitpath,mustWork=TRUE))
      rm(newfit)
    } else {
      sel <- old; new_c <- old_c
    }
    selected_diag[[length(selected_diag)+1L]] <- sel$diag
    if(nrow(sel$bad)) flagged[[length(flagged)+1L]] <- sel$bad
    posterior_results[[length(posterior_results)+1L]] <- new_c$result
    contrast_diag[[length(contrast_diag)+1L]] <- new_c$diagnostics
    source_manifest[[length(source_manifest)+1L]] <- data.frame(
      metric=metric,tract=roi,original_status=old$diag$status,
      selected_status=sel$diag$status,selected_version=sel$diag$version,
      selected_file=sel$diag$model_file)
    m <- merge(old_c$result[,c('contrast','estimate','lower','upper','p_tail_raw')],
               new_c$result[,c('contrast','estimate','lower','upper','p_tail_raw')],
               by='contrast',suffixes=c('_original','_selected'))
    m$metric <- metric;m$tract <- roi;m$version <- sel$diag$version
    m$delta_estimate <- m$estimate_selected-m$estimate_original
    comparisons[[length(comparisons)+1L]] <- m
    cat(sprintf('[%s %02d/43] %-29s selected=%-9s status=%-6s flagged=%d; max contrast Rhat %.5f\n',
      metric,i,roi,sel$diag$version,sel$diag$status,
      sel$diag$flagged_parameters,max(new_c$diagnostics$rhat)))
    rm(oldfit,old,sel,old_c,new_c)
    invisible(gc(verbose=FALSE))
  }
  extras <- setdiff(normalizePath(refit_files,mustWork=TRUE),used_refits)
  if(length(extras)) stop('Unexpected unused refit(s) for ',metric,': ',paste(extras,collapse='; '))
}

D <- do.call(rbind,selected_diag)
P <- do.call(rbind,posterior_results)
C <- do.call(rbind,contrast_diag)
M <- do.call(rbind,source_manifest)
CMP <- do.call(rbind,comparisons)
BAD <- if(length(flagged)) do.call(rbind,flagged) else data.frame()
if(nrow(D)!=129L || nrow(P)!=129L*9L || nrow(C)!=129L*9L || nrow(M)!=129L)
  stop('Completeness failure: incorrect row count')
if(any(C$flagged)) stop('Longitudinal convergence check failed')
for(metric in names(specs)) {
  nreview <- sum(D$metric==metric & D$status=='REVIEW')
  if(nreview!=expected_remaining_review[[metric]])
    stop(metric,': expected ',expected_remaining_review[[metric]],
         ' model-wide REVIEW statuses, found ',nreview,
         '. Inspect before publishing.')
}

# BH only for 3 interaction contrasts, each independently across 43 ROIs.
interaction_names <- contrasts[1:3]
P$q_BH <- NA_real_;P$fdr_significant <- NA
for(metric in names(specs)) for(ct in interaction_names) {
  idx <- which(P$metric==metric & P$contrast==ct)
  if(length(idx)!=43L) stop('BH family size error: ',metric,' ',ct)
  P$q_BH[idx] <- p.adjust(P$p_tail[idx],method='BH')
  P$fdr_significant[idx] <- P$q_BH[idx]<0.05
}
I <- P[P$contrast %in% interaction_names,,drop=FALSE]
W <- P[!(P$contrast %in% interaction_names),,drop=FALSE]
stopifnot(nrow(I)==387L,nrow(W)==774L)
count <- aggregate(cbind(ci_excludes_zero,fdr_significant)~metric+contrast,
                   data=I,FUN=sum)
count <- merge(count,aggregate(q_BH~metric+contrast,data=I,FUN=min),
               by=c('metric','contrast'))
count$n_tests <- 43L
count <- count[,c('metric','contrast','n_tests','ci_excludes_zero','fdr_significant','q_BH')]
names(count)[names(count)=='q_BH'] <- 'minimum_q_BH'
count <- count[order(match(count$metric,names(specs)),match(count$contrast,interaction_names)),]

write.csv(D,file.path(out,'selected_129_model_convergence.csv'),row.names=FALSE)
write.csv(M,file.path(out,'selected_model_manifest.csv'),row.names=FALSE)
write.csv(BAD,file.path(out,'remaining_modelwide_flagged_parameters.csv'),row.names=FALSE)
write.csv(C,file.path(out,'all_1161_longitudinal_contrast_diagnostics.csv'),row.names=FALSE)
write.csv(I,file.path(out,'PROVISIONAL_387_group_time_interactions_BHFDR.csv'),row.names=FALSE)
write.csv(W,file.path(out,'PROVISIONAL_774_within_group_changes.csv'),row.names=FALSE)
write.csv(count,file.path(out,'PROVISIONAL_BHFDR_counts.csv'),row.names=FALSE)
write.csv(I[!is.na(I$fdr_significant)&I$fdr_significant,,drop=FALSE],
          file.path(out,'PROVISIONAL_significant_interactions.csv'),row.names=FALSE)
write.csv(CMP,file.path(out,'old_vs_selected_wholeROI_contrast_comparison.csv'),row.names=FALSE)
write.csv(CMP[CMP$metric=='FD' & CMP$tract=='SCR_r',,drop=FALSE],
          file.path(out,'FD_SCR_r_original_vs_selected.csv'),row.names=FALSE)

cat('\n=== MODEL-WIDE DIAGNOSTICS (WARNINGS RETAINED) ===\n')
print(as.data.frame(table(metric=D$metric,status=D$status)),row.names=FALSE)
cat('Models with remaining model-wide warnings:',sum(D$status=='REVIEW'),'of 129\n')
cat('\n=== ALL LONGITUDINAL CONTRAST DIAGNOSTICS ===\n')
cat('Contrasts checked:',nrow(C),'flagged:',sum(C$flagged),
    'max Rhat:',max(C$rhat),'min bulk ESS:',min(C$ess_bulk),
    'min tail ESS:',min(C$ess_tail),'\n')
cat('\n=== PROVISIONAL BH-FDR RESULTS ===\n')
print(count,row.names=FALSE)
cat('\n=== PROVISIONAL SIGNIFICANT INTERACTIONS ===\n')
print(I[!is.na(I$fdr_significant)&I$fdr_significant,
   c('metric','tract','contrast','estimate','lower','upper','p_tail','q_BH'),drop=FALSE],row.names=FALSE)
cat('\n=== FD SCR_r: OLD VS SELECTED ===\n')
print(CMP[CMP$metric=='FD' & CMP$tract=='SCR_r',,drop=FALSE],row.names=FALSE)
cat('\nPROVISIONAL outputs saved under:',out,'\n')
cat('Interpretation: all selected manuscript contrasts passed convergence checks, but 16 fits retain model-wide warnings.\n')
cat('Posterior-sign tail quantities are Bayesian posterior probabilities, not frequentist p-values.\n')
cat('For zero opposite-sign draws, p_tail uses a conservative finite-draw floor 2/(N+1).\n')
cat('Credible intervals are equal-tailed posterior 95% intervals, possibly different from emmeans HPD intervals.\n')
cat('No models were refitted and no original results were overwritten.\n')
