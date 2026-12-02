#!/usr/bin/env Rscript
## =====================================================================
## Comment 6: motion sensitivity of the three primary group x time
## interactions (same targets as comment 1).
## Each primary brms fit is refitted with two time-varying motion
## covariates added (z-scored mean absolute and mean relative motion from
## eddy QC). Everything else (family, priors, sampler settings, data rows)
## is inherited from the original fit via update().
## DID convention as in the main analysis:
##   DID_b-a = (Control - mTBI)_b - (Control - mTBI)_a
## =====================================================================
suppressPackageStartupMessages({ library(brms); library(posterior); library(dplyr) })

root <- "/path/to/mTBI_Trondheim"
base <- file.path(root, "longitudinal_wholeROI_reanalysis", "POSTREFIT_longitudinal_inference_2026")
qcdir <- file.path(root, "qc")
out  <- file.path(base, "COMMENT6_motion_sensitivity"); dir.create(out, showWarnings = FALSE)
manifest <- read.csv(file.path(base, "selected_model_manifest.csv"), check.names = FALSE)
orig     <- read.csv(file.path(base, "PROVISIONAL_387_group_time_interactions_BHFDR.csv"), check.names = FALSE)

targets <- data.frame(metric = c("FWFA", "FD", "FD"), tract = c("SS_r", "SS_r", "SCR_r"),
                      key_contrast = c("DID_12-00", "DID_12-03", "DID_12-03"))
RHAT_MAX <- 1.01; ESS_MIN <- 400; TD_MAX <- 13
nid <- function(x) sub("\\.0$", "", trimws(as.character(x)))

## ---- motion table (one row per subject x time point) -----------------
TPS <- c("00-admission", "03-months", "12-months")
mot <- bind_rows(lapply(TPS, function(tp) {
  q <- read.csv(file.path(qcdir, tp, "qc_with_outliers.csv"))
  data.frame(subject_id = nid(q$subject_id), tp_code = tp,
             mot_abs = q$avg_total_motion, mot_rel = q$avg_relative_motion)
}))
stopifnot(!any(duplicated(mot[, c("subject_id", "tp_code")])))

tp_code <- function(f) {
  s <- tolower(as.character(f))
  ifelse(grepl("00|72|adm|base", s), "00-admission",
  ifelse(grepl("12", s), "12-months",
  ifelse(grepl("03|3 ?m", s), "03-months", NA)))
}

get_fit <- function(m, tr) {
  f <- manifest$selected_file[manifest$metric == m & manifest$tract == tr]
  stopifnot(length(f) == 1)
  if (!file.exists(f)) f <- file.path(root, "longitudinal_wholeROI_reanalysis", m, "models", basename(f))
  stopifnot(file.exists(f)); readRDS(f)
}

## ---- helpers (identical to comment 1) ---------------------------------
cell_draws <- function(fit) {
  d <- fit$data
  modal <- names(sort(table(d$MR_update), decreasing = TRUE))[1]
  nd <- expand.grid(group_f = levels(d$group_f), timepoint_f = levels(d$timepoint_f))
  nd$age_model_z  <- mean(d$age_model_z); nd$age2_model_z <- mean(d$age2_model_z)
  nd$sex_binary   <- mean(d$sex_binary)
  nd$MR_update    <- if (is.factor(d$MR_update)) factor(modal, levels = levels(d$MR_update)) else as.numeric(modal)
  if ("mot_abs_z" %in% names(d)) { nd$mot_abs_z <- 0; nd$mot_rel_z <- 0 }   # held at sample mean
  nd$subject_id   <- NA
  list(x = posterior_linpred(fit, newdata = nd, re_formula = NA), nd = nd, nchain = nchains(fit))
}
summ <- function(v, nchain, name) {
  N <- length(v); p <- max(2 * min(mean(v > 0), mean(v < 0)), 2 / (N + 1))
  s <- summarise_draws(draws_array(tmp = matrix(v, ncol = nchain)), rhat, ess_bulk, ess_tail)
  data.frame(contrast = name, estimate = mean(v), lower = unname(quantile(v, .025)),
             upper = unname(quantile(v, .975)), p_tail = p,
             rhat = s$rhat, ess_bulk = s$ess_bulk, ess_tail = s$ess_tail)
}
dids <- function(cd) {
  x <- cd$x; nd <- cd$nd; tps <- levels(nd$timepoint_f); stopifnot(length(tps) == 3)
  ctl <- "Control"; tbi <- "TBI"; stopifnot(all(c(ctl, tbi) %in% levels(nd$group_f)))
  col <- function(g, t) which(nd$group_f == g & nd$timepoint_f == t)
  gap <- sapply(tps, function(t) x[, col(ctl, t)] - x[, col(tbi, t)])
  pairs <- list(c(1, 2), c(2, 3), c(1, 3)); lab <- c("DID_03-00", "DID_12-03", "DID_12-00")
  bind_rows(lapply(seq_along(pairs), function(k)
    summ(gap[, pairs[[k]][2]] - gap[, pairs[[k]][1]], cd$nchain, lab[k])))
}
modelwide <- function(fit) {
  s  <- summarise_draws(as_draws_df(fit), rhat, ess_bulk, ess_tail); np <- nuts_params(fit)
  data.frame(max_rhat = max(s$rhat, na.rm = TRUE), min_ess_bulk = min(s$ess_bulk, na.rm = TRUE),
             min_ess_tail = min(s$ess_tail, na.rm = TRUE),
             divergences = sum(np$Value[np$Parameter == "divergent__"]),
             treedepth_hits = sum(np$Value[np$Parameter == "treedepth__"] >= TD_MAX))
}

## ---- refits ------------------------------------------------------------
res <- list(); mw <- list(); coefs <- list()
for (i in seq_len(nrow(targets))) {
  tg <- targets[i, ]; cat(sprintf("\n[%d/3] %s %s\n", i, tg$metric, tg$tract))
  fit0 <- get_fit(tg$metric, tg$tract); d <- fit0$data
  if (i == 1) { cat("   timepoint_f levels:", levels(d$timepoint_f), "\n   group_f levels:", levels(d$group_f), "\n") }

  d$subject_id <- nid(d$subject_id); d$tp_code <- tp_code(d$timepoint_f)
  stopifnot(!anyNA(d$tp_code), length(unique(d$tp_code)) == 3)
  d <- left_join(d, mot, by = c("subject_id", "tp_code"))
  n_miss <- sum(is.na(d$mot_abs))
  cat(sprintf("   rows %d; rows without motion %d\n", nrow(d), n_miss))
  stopifnot(n_miss == 0)
  d$mot_abs_z <- as.numeric(scale(d$mot_abs)); d$mot_rel_z <- as.numeric(scale(d$mot_rel))

  b0 <- dids(cell_draws(fit0))
  o  <- orig[orig$metric == tg$metric & orig$tract == tg$tract, c("contrast", "estimate")]
  chk <- merge(b0[, c("contrast", "estimate")], o, by = "contrast", suffixes = c("_recomputed", "_csv"))
  stopifnot(nrow(chk) == 3, all(abs(chk$estimate_recomputed - chk$estimate_csv) <= 0.02 * abs(chk$estimate_csv) + 1e-6))
  cat("   reproduction of primary DIDs: passed\n")

  fit1 <- update(fit0, formula. = ~ . + mot_abs_z + mot_rel_z, newdata = d,
                 cores = 4, seed = 2028, control = list(adapt_delta = 0.99, max_treedepth = TD_MAX))
  saveRDS(fit1, file.path(out, paste0("motion_", tg$metric, "_", tg$tract, ".rds")))
  b1 <- dids(cell_draws(fit1))
  mw[[i]] <- cbind(metric = tg$metric, tract = tg$tract, modelwide(fit1))
  fx <- as.data.frame(fixef(fit1))[c("mot_abs_z", "mot_rel_z"), ]
  coefs[[i]] <- cbind(metric = tg$metric, tract = tg$tract, term = rownames(fx), fx)

  res[[i]] <- b0 %>% select(contrast, estimate, lower, upper, p_tail) %>%
    left_join(b1 %>% select(contrast, estimate, lower, upper, p_tail, rhat, ess_bulk, ess_tail),
              by = "contrast", suffix = c("_primary", "_motion")) %>%
    mutate(metric = tg$metric, tract = tg$tract, key = contrast == tg$key_contrast,
           pct_retained = 100 * estimate_motion / estimate_primary,
           cri_excl_0_motion = lower_motion > 0 | upper_motion < 0)
}
res <- bind_rows(res); mw <- bind_rows(mw); coefs <- bind_rows(coefs)
write.csv(res, file.path(out, "motion_adjusted_DIDs.csv"), row.names = FALSE)
write.csv(mw, file.path(out, "motion_modelwide_convergence.csv"), row.names = FALSE)
write.csv(coefs, file.path(out, "motion_coefficients.csv"), row.names = FALSE)

cat("\n=== DIDs: primary vs motion-adjusted (key = previously reported contrast) ===\n")
print(res %>% select(metric, tract, contrast, key, estimate_primary, lower_primary, upper_primary,
                     estimate_motion, lower_motion, upper_motion, p_tail_motion, pct_retained,
                     cri_excl_0_motion, rhat, ess_bulk) %>%
      mutate(across(where(is.numeric), ~ signif(.x, 4))), row.names = FALSE)
cat("\n=== Motion coefficients ===\n"); print(coefs, row.names = FALSE)
cat("\n=== Model-wide convergence ===\n"); print(mw, row.names = FALSE)
