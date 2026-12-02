#!/usr/bin/env Rscript
## =====================================================================
## Comment 1: targeted post hoc sensitivity analyses of the three
## previously identified group x time interactions.
##  (a) Scanner software-update status by group x time point
##  (b) Log-scale refits (same specification, same observations).
##      A common multiplicative shift at a time point becomes additive on
##      the log scale and is absorbed by the time-point main effect.
##      Not addressed: registration / fixel-correspondence differences or
##      spatially heterogeneous scaling between time-point templates.
## DID convention: DID_b-a = (Control - mTBI)_b - (Control - mTBI)_a
##                         = deltaControl - deltaMTBI   (as in the main analysis)
## =====================================================================
suppressPackageStartupMessages({ library(brms); library(posterior); library(dplyr) })

root <- "/path/to/mTBI_Trondheim"
base <- file.path(root, "longitudinal_wholeROI_reanalysis", "POSTREFIT_longitudinal_inference_2026")
out  <- file.path(base, "COMMENT1_logscale_sensitivity"); dir.create(out, showWarnings = FALSE)
manifest <- read.csv(file.path(base, "selected_model_manifest.csv"), check.names = FALSE)
orig     <- read.csv(file.path(base, "PROVISIONAL_387_group_time_interactions_BHFDR.csv"), check.names = FALSE)

targets <- data.frame(metric = c("FWFA", "FD", "FD"), tract = c("SS_r", "SS_r", "SCR_r"),
                      response = c("FA_fwe_mean", "FD_mean", "FD_mean"),
                      key_contrast = c("DID_12-00", "DID_12-03", "DID_12-03"))
RHAT_MAX <- 1.01; ESS_MIN <- 400; TD_MAX <- 13

get_fit <- function(m, tr) {
  f <- manifest$selected_file[manifest$metric == m & manifest$tract == tr]
  stopifnot(length(f) == 1)
  if (!file.exists(f)) f <- file.path(root, "longitudinal_wholeROI_reanalysis", m, "models", basename(f))
  stopifnot(file.exists(f)); readRDS(f)
}

## ---- cell-mean draws with chain structure preserved ---------------------
## Covariates held at sample means (age terms, sex) and modal MR_update.
## DIDs on the modelled scale are invariant to these values (no covariate
## interactions); the raw-scale ratio-of-ratios depends on them slightly.
cell_draws <- function(fit, scale = c("linpred", "epred")) {
  scale <- match.arg(scale); d <- fit$data
  modal <- names(sort(table(d$MR_update), decreasing = TRUE))[1]
  nd <- expand.grid(group_f = levels(d$group_f), timepoint_f = levels(d$timepoint_f))
  nd$age_model_z  <- mean(d$age_model_z); nd$age2_model_z <- mean(d$age2_model_z)
  nd$sex_binary   <- mean(d$sex_binary)
  nd$MR_update    <- if (is.factor(d$MR_update)) factor(modal, levels = levels(d$MR_update)) else as.numeric(modal)
  nd$subject_id   <- NA
  x <- if (scale == "linpred") posterior_linpred(fit, newdata = nd, re_formula = NA)
       else posterior_epred(fit, newdata = nd, re_formula = NA)
  list(x = x, nd = nd, nchain = nchains(fit))
}
summ <- function(v, nchain, name) {
  N <- length(v); p <- max(2 * min(mean(v > 0), mean(v < 0)), 2 / (N + 1))
  arr <- draws_array(tmp = matrix(v, ncol = nchain))          # rows = iterations, cols = chains
  s <- summarise_draws(arr, rhat, ess_bulk, ess_tail)
  data.frame(contrast = name, estimate = mean(v), lower = unname(quantile(v, .025)),
             upper = unname(quantile(v, .975)), p_tail = p,
             rhat = s$rhat, ess_bulk = s$ess_bulk, ess_tail = s$ess_tail)
}
dids <- function(cd, transform = identity) {
  x <- cd$x; nd <- cd$nd; tps <- levels(nd$timepoint_f)
  stopifnot(length(tps) == 3)
  ctl <- "Control"; tbi <- "TBI"; stopifnot(all(c(ctl, tbi) %in% levels(nd$group_f)))
  col <- function(g, t) which(nd$group_f == g & nd$timepoint_f == t)
  gap <- sapply(tps, function(t) x[, col(ctl, t)] - x[, col(tbi, t)])   # Control - mTBI per visit
  pairs <- list(c(1, 2), c(2, 3), c(1, 3))
  lab <- c("DID_03-00", "DID_12-03", "DID_12-00")
  bind_rows(lapply(seq_along(pairs), function(k) {
    a <- pairs[[k]][1]; b <- pairs[[k]][2]
    summ(transform(gap[, b] - gap[, a]), cd$nchain, lab[k]) }))
}
## Raw-scale ratio of proportional changes: (C_b/C_a)/(M_b/M_a) - 1, in %
ratio_raw <- function(cd) {
  x <- cd$x; nd <- cd$nd; tps <- levels(nd$timepoint_f)
  ctl <- "Control"; tbi <- "TBI"; stopifnot(all(c(ctl, tbi) %in% levels(nd$group_f)))
  col <- function(g, t) which(nd$group_f == g & nd$timepoint_f == t)
  pairs <- list(c(1, 2), c(2, 3), c(1, 3)); lab <- c("DID_03-00", "DID_12-03", "DID_12-00")
  bind_rows(lapply(seq_along(pairs), function(k) {
    a <- tps[pairs[[k]][1]]; b <- tps[pairs[[k]][2]]
    v <- 100 * ((x[, col(ctl, b)] / x[, col(ctl, a)]) / (x[, col(tbi, b)] / x[, col(tbi, a)]) - 1)
    s <- summ(v, cd$nchain, lab[k])
    data.frame(contrast = lab[k], rawfit_pct = s$estimate, rawfit_pct_lower = s$lower, rawfit_pct_upper = s$upper) }))
}
modelwide <- function(fit) {
  s  <- summarise_draws(as_draws_df(fit), rhat, ess_bulk, ess_tail)
  np <- nuts_params(fit)
  data.frame(max_rhat = max(s$rhat, na.rm = TRUE), min_ess_bulk = min(s$ess_bulk, na.rm = TRUE),
             min_ess_tail = min(s$ess_tail, na.rm = TRUE),
             n_flagged = sum(s$rhat > RHAT_MAX | s$ess_bulk < ESS_MIN | s$ess_tail < ESS_MIN, na.rm = TRUE),
             divergences = sum(np$Value[np$Parameter == "divergent__"]),
             treedepth_hits = sum(np$Value[np$Parameter == "treedepth__"] >= TD_MAX))
}

## ---- (a) MR_update by group x time point --------------------------------
d0 <- get_fit("FD", "SCR_r")$data
cat("\n=== (a) Scanner software-update status by group x time point ===\n")
tab <- xtabs(~ group_f + timepoint_f + MR_update, d0)
print(ftable(tab))
cat("\nRow proportions (within group x time point):\n")
print(round(prop.table(ftable(tab), 1), 3))
write.csv(as.data.frame(tab), file.path(out, "MRupdate_by_group_timepoint.csv"), row.names = FALSE)

## ---- (b) sign-convention check against the primary output, then log refits
pri <- c(prior(normal(0, 0.5), class = "b"),
         prior(exponential(1), class = "sd"),
         prior(exponential(1), class = "sigma"))
res <- list(); mw <- list()
for (i in seq_len(nrow(targets))) {
  tg <- targets[i, ]; cat(sprintf("\n[%d/3] %s %s\n", i, tg$metric, tg$tract))
  fit0 <- get_fit(tg$metric, tg$tract); d <- fit0$data

  ## sign/convention check: our DID function must reproduce the primary CSV
  chk <- dids(cell_draws(fit0, "linpred"))
  o   <- orig[orig$metric == tg$metric & orig$tract == tg$tract, c("contrast", "estimate", "lower", "upper")]
  m   <- merge(chk[, c("contrast", "estimate")], o, by = "contrast", suffixes = c("_recomputed", "_csv"))
  print(m, row.names = FALSE)
  stopifnot(nrow(m) == 3,
            all(abs(m$estimate_recomputed - m$estimate_csv) <= 0.02 * abs(m$estimate_csv) + 1e-6))
  cat("   sign/convention check passed\n")

  stopifnot(tg$response %in% names(d), all(d[[tg$response]] > 0))
  d$log_y <- log(d[[tg$response]])
  fit <- brm(log_y ~ group_f * timepoint_f + age_model_z + age2_model_z + sex_binary + MR_update + (1 | subject_id),
             data = d, family = gaussian(), prior = pri, chains = 4, cores = 4,
             iter = 8000, warmup = 2000, seed = 2028,
             control = list(adapt_delta = 0.99, max_treedepth = TD_MAX),
             file = file.path(out, paste0("log_", tg$metric, "_", tg$tract)))
  if (i == 1) { cat("\n   Priors (log-scale model):\n"); print(prior_summary(fit)) }
  mw[[i]] <- cbind(metric = tg$metric, tract = tg$tract, modelwide(fit))
  print(mw[[i]], row.names = FALSE)

  lg <- dids(cell_draws(fit, "linpred"))
  pc <- dids(cell_draws(fit, "linpred"), transform = function(v) 100 * (exp(v) - 1)) |>
        transmute(contrast, log_pct = estimate, log_pct_lower = lower, log_pct_upper = upper)
  rr <- ratio_raw(cell_draws(fit0, "epred"))
  o2 <- o; names(o2)[-1] <- paste0(names(o2)[-1], "_raw")
  res[[i]] <- lg |> left_join(pc, by = "contrast") |> left_join(rr, by = "contrast") |>
    left_join(o2, by = "contrast") |>
    mutate(metric = tg$metric, tract = tg$tract, key = contrast == tg$key_contrast,
           sign_kept = sign(estimate) == sign(estimate_raw),
           cri_excl_0 = lower > 0 | upper < 0,
           conv_ok = rhat <= RHAT_MAX & ess_bulk >= ESS_MIN & ess_tail >= ESS_MIN)
}
res <- bind_rows(res); mw <- bind_rows(mw)
write.csv(res, file.path(out, "logscale_vs_raw_DIDs.csv"), row.names = FALSE)
write.csv(mw,  file.path(out, "logscale_modelwide_convergence.csv"), row.names = FALSE)

cat("\n=== Log-scale DIDs; % = 100*(exp(DID)-1) vs ratio of proportional changes from raw fit ===\n")
print(res |> select(metric, tract, contrast, key, estimate, lower, upper, p_tail, rhat, ess_bulk, ess_tail,
                    log_pct, log_pct_lower, log_pct_upper, rawfit_pct, rawfit_pct_lower, rawfit_pct_upper,
                    sign_kept, cri_excl_0, conv_ok) |>
        mutate(across(where(is.numeric), ~ signif(.x, 4))), row.names = FALSE)
cat("\n=== Model-wide convergence (criteria as Table S6C) ===\n"); print(mw, row.names = FALSE)
cat("\nKey contrasts robust to common multiplicative time-point scaling if: sign_kept, cri_excl_0, conv_ok\n",
    "all TRUE for key == TRUE rows, and log_pct close to rawfit_pct.\n")
