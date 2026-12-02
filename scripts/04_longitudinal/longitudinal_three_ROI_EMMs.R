#!/usr/bin/env Rscript
# READ-ONLY posterior estimated marginal means for the three longitudinal findings.
# Existing saved brms fits only; no model refits, new significance tests, or FDR changes.
# Population-level means standardised to the SAME 231-person covariate reference
# at every group x visit. The scanner-update covariate is held at its modal value.
# This removes participant random intercepts from predictions (re_formula=NA).
# Output: EMMs, all within-group changes, three difference-in-differences,
# model/data audit and 3 individual PDF/PNG trajectory plots.

suppressPackageStartupMessages(library(brms))
options(stringsAsFactors=FALSE)
args <- commandArgs(trailingOnly=TRUE)
root <- if(length(args)>=1) args[1] else
  '/path/to/mTBI_Trondheim'
base <- file.path(root,'longitudinal_wholeROI_reanalysis','POSTREFIT_longitudinal_inference_2026')
out <- if(length(args)>=2) args[2] else file.path(base,'EMM_three_selected_longitudinal_findings')
manifest_path <- file.path(base,'selected_model_manifest.csv')
interaction_path <- file.path(base,'PROVISIONAL_387_group_time_interactions_BHFDR.csv')
if(!file.exists(manifest_path)) stop('Missing model manifest: ',manifest_path)
if(!file.exists(interaction_path)) stop('Missing interaction CSV: ',interaction_path)
manifest <- read.csv(manifest_path,check.names=FALSE)
reference <- read.csv(interaction_path,check.names=FALSE)
if(!all(c('metric','tract','selected_file') %in% names(manifest))) stop('Invalid manifest columns')
if(anyDuplicated(manifest[,c('metric','tract')])) stop('Duplicated metric/tract in manifest')
if(!all(c('metric','tract','contrast','estimate','q_BH') %in% names(reference))) stop('Invalid contrast CSV')

# These are the 3 unique effects found in selected vs full-43-ROI analyses.
targets <- data.frame(metric=c('FWFA','FD','FD'),tract=c('SS_r','SS_r','SCR_r'),
                      primary_interval=c('DID_12-00','DID_12-03','DID_12-03'))
times <- c('tp00','tp03','tp12')
tlabels <- c('72 hours','3 months','12 months')
groups <- c('TBI','Control')
qc <- function(x) { z<-unname(quantile(x,c(.025,.975),names=FALSE));
  c(estimate=mean(x),lower=z[1],upper=z[2]) }
fix_type <- function(v,template) {
  if(is.factor(template)) return(factor(v,levels=levels(template)))
  if(is.integer(template)) return(as.integer(v))
  if(is.numeric(template)) return(as.numeric(v))
  if(is.logical(template)) return(as.logical(v))
  as.character(v)
}
get_model <- function(m,tr) {
  a <- manifest[manifest$metric==m & manifest$tract==tr,,drop=FALSE]
  if(nrow(a)!=1L) stop('Model absent from manifest: ',m,' ',tr)
  path <- a$selected_file[1]
  if(!file.exists(path)) {
    # Fallback to original model, only when the manifest explicitly says it was selected.
    path2 <- file.path(root,'longitudinal_wholeROI_reanalysis',m,'models',basename(path))
    if(!file.exists(path2)) stop('Cannot locate selected fit: ',path)
    path <- path2
  }
  list(fit=readRDS(path),path=path)
}

emm_rows<-list();change_rows<-list();did_rows<-list();audit_rows<-list();diff_rows<-list()
for(j in seq_len(nrow(targets))) {
  m<-targets$metric[j]; tr<-targets$tract[j]
  cat(sprintf('\n[%d/3] %s %s\n',j,m,tr))
  model <- get_model(m,tr); fit <- model$fit
  stopifnot(inherits(fit,'brmsfit'))
  d<-fit$data
  cols<-c('subject_id','group_f','timepoint_f','age_model_z',
          'age2_model_z','sex_binary','MR_update')
  if(!all(cols %in% names(d))) stop('Missing model covariates: ',paste(setdiff(cols,names(d)),collapse=', '))
  if(nrow(d)!=530L || length(unique(d$subject_id))!=231L) stop('Unexpected model sample for ',m,' ',tr)
  if(!setequal(as.character(unique(d$group_f)),groups) ||
     !setequal(as.character(unique(d$timepoint_f)),times)) stop('Unexpected factor levels')
  d <- d[order(match(as.character(d$timepoint_f),times)),,drop=FALSE]
  population <- d[!duplicated(d$subject_id),,drop=FALSE]
  if(nrow(population)!=231L) stop('Reference population should include 231 individuals')
  # A single scanner covariate value at all visits/groups ensures that changes
  # are NOT driven by differing scanner-update distributions between visits.
  mr_tab <- sort(table(as.character(d$MR_update)),decreasing=TRUE)
  modal_mr <- names(mr_tab)[1]
  population$MR_update <- fix_type(rep(modal_mr,nrow(population)),d$MR_update)
  draws <- list()
  for(g in groups) for(t in times) {
    nd <- population
    nd$group_f <- fix_type(rep(g,nrow(nd)),d$group_f)
    nd$timepoint_f <- fix_type(rep(t,nrow(nd)),d$timepoint_f)
    # For Gaussian/identity response: posterior_epred is the conditional mean.
    # 1 visit/group at a time to limit RAM use; draw alignment is preserved.
    pred <- brms::posterior_epred(fit,newdata=nd,re_formula=NA)
    if(!is.matrix(pred) || ncol(pred)!=nrow(nd)) stop('Unexpected posterior_epred shape for ',m,tr)
    draws[[paste(g,t,sep='.')]] <- rowMeans(pred)
    s<-qc(draws[[paste(g,t,sep='.')]])
    emm_rows[[length(emm_rows)+1L]] <- data.frame(metric=m,tract=tr,
      group=g,timepoint=t,estimated_marginal_mean=s[1],lower_95_CrI=s[2],
      upper_95_CrI=s[3],n_draws=nrow(pred),reference_n=nrow(population),
      scanner_MR_update_reference=modal_mr)
    rm(pred,nd);invisible(gc(verbose=FALSE))
  }
  for(t in times) {
    s <- qc(draws[[paste('Control',t,sep='.')]] - draws[[paste('TBI',t,sep='.')]])
    diff_rows[[length(diff_rows)+1L]] <- data.frame(metric=m,tract=tr,timepoint=t,
      diff_control_minus_mTBI=s[1],lower_95_CrI=s[2],upper_95_CrI=s[3])
  }
  intervals <- list('DID_03-00'=c('tp00','tp03'),
                    'DID_12-03'=c('tp03','tp12'),
                    'DID_12-00'=c('tp00','tp12'))
  for(interval in names(intervals)) {
    v <- intervals[[interval]]
    delta <- list()
    for(g in groups) {
      delta[[g]] <- draws[[paste(g,v[2],sep='.')]]-draws[[paste(g,v[1],sep='.')]]
      s<-qc(delta[[g]])
      change_rows[[length(change_rows)+1L]] <- data.frame(metric=m,tract=tr,
        group=g,contrast=interval,estimate=s[1],lower_95_CrI=s[2],upper_95_CrI=s[3])
    }
    # Same convention as longitudinal manuscript: Control change minus TBI change.
    did <- delta[['Control']]-delta[['TBI']]
    s<-qc(did)
    ref <- reference[reference$metric==m & reference$tract==tr & reference$contrast==interval,,drop=FALSE]
    if(nrow(ref)!=1L) stop('Missing interaction reference ',m,' ',tr,' ',interval)
    if(abs(s[1]-ref$estimate[1])>1e-4) stop('DID does not match source table; inspect model/covariate coding: ',m,' ',tr,' ',interval,
      ' computed=',s[1],'; expected=',ref$estimate[1])
    did_rows[[length(did_rows)+1L]] <- data.frame(metric=m,tract=tr,contrast=interval,
      estimate=s[1],lower_95_CrI=s[2],upper_95_CrI=s[3],
      original_43ROI_q_BH=ref$q_BH[1],
      is_primary_reported_interval=interval==targets$primary_interval[j])
  }
  audit_rows[[length(audit_rows)+1L]] <- data.frame(metric=m,tract=tr,
    selected_model_file=model$path,n_model_rows=nrow(fit$data),
    n_reference_subjects=nrow(population),modal_MR_update=modal_mr,
    age_z_reference_mean=mean(population$age_model_z),
    sex_reference_mean=mean(as.numeric(as.character(population$sex_binary)),na.rm=TRUE))
  rm(fit,d,model,population,draws);invisible(gc(verbose=FALSE))
}
emms<-do.call(rbind,emm_rows)
changes<-do.call(rbind,change_rows)
dids<-do.call(rbind,did_rows)
audit<-do.call(rbind,audit_rows)
diffs<-do.call(rbind,diff_rows)
dir.create(out,recursive=TRUE,showWarnings=FALSE)
write.csv(emms,file.path(out,'EMM_three_ROIs_18_group_visit_means.csv'),row.names=FALSE)
write.csv(changes,file.path(out,'EMM_three_ROIs_18_within_group_changes.csv'),row.names=FALSE)
write.csv(dids,file.path(out,'EMM_three_ROIs_9_DID_reference_43ROI_q.csv'),row.names=FALSE)
write.csv(audit,file.path(out,'EMM_model_and_reference_population_audit.csv'),row.names=FALSE)
write.csv(diffs,file.path(out,'EMM_three_ROIs_group_difference_by_visit.csv'),row.names=FALSE)

# Separate PDF and PNG for each metric/ROI. Descriptive means/CIs, no significance stars.
makeplot <- function(z,tag) {
  yy<-range(c(z$lower_95_CrI,z$upper_95_CrI));
  yr<-diff(yy); if(yr==0) yr<-max(abs(yy[1]),1)*.08
  yy<-yy+c(-.15,.15)*yr
  plot(NA,xlim=c(.7,3.3),ylim=yy,xaxt='n',xlab='Imaging time point',
       ylab='Model-adjusted metric value',main=tag)
  axis(1,at=1:3,labels=tlabels)
  for(k in seq_along(groups)) {
    g<-groups[k];sub<-z[z$group==g,,drop=FALSE]
    sub<-sub[match(times,sub$timepoint),,drop=FALSE]
    xx<-1:3+(k-1.5)*.085
    col<-c('#2471A3','#D35400')[k]
    segments(xx,sub$lower_95_CrI,xx,sub$upper_95_CrI,col=col,lwd=1.8)
    points(xx,sub$estimated_marginal_mean,pch=c(16,17)[k],col=col,cex=1.15)
    lines(xx,sub$estimated_marginal_mean,col=col,lwd=1.6)
  }
  legend('topleft',legend=c('mTBI','Controls'),col=c('#2471A3','#D35400'),
         pch=c(16,17),lty=1,bty='n')
  mtext('Posterior means and 95% CrIs; absolute levels include time-point-specific processing shifts',
        side=1,line=3.5,cex=.7)
}
for(j in seq_len(nrow(targets))) {
  m<-targets$metric[j];tr<-targets$tract[j]
  z<-emms[emms$metric==m & emms$tract==tr,,drop=FALSE]
  label<-paste(m,tr,sep='_');
  pdf(file.path(out,paste0('EMM_',label,'.pdf')),width=7.2,height=5.2)
  par(mar=c(6,4.5,3,1));makeplot(z,paste(m,tr));dev.off()
  png(file.path(out,paste0('EMM_',label,'.png')),width=1800,height=1300,res=250)
  par(mar=c(6,4.5,3,1));makeplot(z,paste(m,tr));dev.off()
}
cat('\n=== MODEL-ADJUSTED ESTIMATED MARGINAL MEANS ===\n')
print(emms[,c('metric','tract','group','timepoint','estimated_marginal_mean','lower_95_CrI','upper_95_CrI')],
      row.names=FALSE,digits=6)
cat('\n=== WITHIN-GROUP CHANGES FOR RELEVANT INTERVALS ===\n')
focus <- merge(changes,targets[,c('metric','tract','primary_interval')],by=c('metric','tract'))
print(focus[focus$contrast==focus$primary_interval,c('metric','tract','group','contrast','estimate','lower_95_CrI','upper_95_CrI')],row.names=FALSE,digits=6)
cat('\n=== RELEVANT DIDs (ORIGINAL 43-ROI FDR UNCHANGED) ===\n')
print(dids[dids$is_primary_reported_interval,c('metric','tract','contrast','estimate','lower_95_CrI','upper_95_CrI','original_43ROI_q_BH')],
      row.names=FALSE,digits=6)
cat('\n=== CONTROL - mTBI DIFFERENCE AT EACH VISIT ===\n')
print(diffs,row.names=FALSE,digits=4)
cat('\nSaved all CSV and descriptive PDF/PNG plots to: ',out,'\n',sep='')
cat('NOTE: these are conditional population-level mean predictions, NOT posterior predictive observations.\n')
cat('No new hypothesis tests performed and no FDR recalculated.\n')
