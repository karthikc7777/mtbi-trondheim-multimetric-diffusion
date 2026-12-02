#!/usr/bin/env Rscript
# Targeted 8000-iteration convergence refits for 15 FD and 8 FW-FA ROIs.
# The successfully refitted FD body_CC is intentionally EXCLUDED.
# Each saved brmsfit is updated WITHOUT rebuilding the analysis data or changing
# formula, likelihood, priors, or covariates. Original models/tables are untouched.
# Run: BRMS_CHAINS=4 BRMS_ITER=8000 BRMS_WARMUP=2000 BRMS_CORES=4 \
#      Rscript refit_flagged_FD_FWFA_8000.R
# Optionally run one metric: Rscript refit_flagged_FD_FWFA_8000.R FD
#                          Rscript refit_flagged_FD_FWFA_8000.R FWFA
# Resume-safe: existing *validated* refits are audited, never overwritten.

suppressPackageStartupMessages({
  library(brms)
  library(posterior)
})

root <- "/path/to/mTBI_Trondheim"
analysis_root <- file.path(root, "longitudinal_wholeROI_reanalysis")

# Exact flagged ROI lists from the all-parameter audit on 2026-11-18.
# FD body_CC already passed at 8000/2000 and MUST NOT be repeated.
settings <- list(
  FD = list(
    rois = c("ACR_l", "ACR_r", "Cingulum_cingulate_gyrus_r", "Fx",
             "genu_CC", "MCP", "PCR_l", "PCR_r", "PTR_l", "PTR_r",
             "SCR_l", "SLF_l", "SLF_r", "splenium_CC", "UF_l"),
    prefix = "brms_fd_"
  ),
  FWFA = list(
    rois = c("ACR_r", "body_CC", "genu_CC", "PTR_l",
             "splenium_CC", "SS_l", "UF_l", "UF_r"),
    prefix = "brms_FA_fwe_"
  )
)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1 || (length(args) == 1 && !(args %in% names(settings)))) {
  stop("Optional single argument must be FD or FWFA")
}
metrics <- if (length(args)) args else names(settings)

get_env_int <- function(key, default) {
  value <- suppressWarnings(as.integer(Sys.getenv(key, unset = as.character(default))))
  if (is.na(value) || value < 1L) stop("Invalid ", key)
  value
}
chains <- get_env_int("BRMS_CHAINS", 4L)
iter <- get_env_int("BRMS_ITER", 8000L)
warmup <- get_env_int("BRMS_WARMUP", 2000L)
cores <- get_env_int("BRMS_CORES", 4L)
seed <- 2028L
if (chains != 4L || iter != 8000L || warmup != 2000L || cores > chains) {
  stop("Required: BRMS_CHAINS=4 BRMS_ITER=8000 BRMS_WARMUP=2000; BRMS_CORES <= 4")
}
options(mc.cores = cores)

parameter_type <- function(v) {
  if (grepl("^r_subject_id|^z_1", v)) return("Participant random effect")
  if (grepl("^b_|^Intercept$", v)) return("Fixed effect")
  if (grepl("^sd_", v)) return("Random-effect SD")
  if (identical(v, "sigma")) return("Residual SD")
  return("Other")
}

# Diagnostic and metadata audit of a brmsfit; works for brand-new AND resumed files.
audit_fit <- function(fit, metric, roi, model_file, tables_dir) {
  draws <- posterior::as_draws_array(fit)
  n_draw <- dim(draws)[1]
  n_chain <- dim(draws)[2]
  if (n_draw != iter - warmup || n_chain != chains) {
    stop("Wrong retained draws for ", metric, " ", roi, ": ", n_draw, " x ", n_chain)
  }
  meta_iter <- NA_integer_
  meta_warmup <- NA_integer_
  if (methods::is(fit$fit, "stanfit")) {
    meta_iter <- as.integer(fit$fit@sim$iter)
    meta_warmup <- as.integer(fit$fit@sim$warmup)
  } else {
    metadata <- tryCatch(fit$fit$metadata(), error = function(e) NULL)
    if (!is.null(metadata$iter_sampling) && !is.null(metadata$iter_warmup)) {
      meta_iter <- as.integer(metadata$iter_sampling + metadata$iter_warmup)
      meta_warmup <- as.integer(metadata$iter_warmup)
    }
  }
  if ((!is.na(meta_iter) && meta_iter != iter) ||
      (!is.na(meta_warmup) && meta_warmup != warmup)) {
    stop("Sampling metadata mismatch for ", metric, " ", roi)
  }
  s <- as.data.frame(posterior::summarise_draws(
    draws, "rhat", "ess_bulk", "ess_tail"
  ))
  s$parameter_type <- vapply(s$variable, parameter_type, character(1))
  s$flagged <- !is.finite(s$rhat) | !is.finite(s$ess_bulk) |
    !is.finite(s$ess_tail) | s$rhat > 1.01 | s$ess_bulk < 400 | s$ess_tail < 400
  s$metric <- metric
  s$tract <- roi
  np <- tryCatch(brms::nuts_params(fit), error = function(e) NULL)
  divergences <- NA_integer_
  tree_hits <- NA_integer_
  if (!is.null(np) && all(c("Parameter", "Value") %in% names(np))) {
    divergences <- sum(np$Parameter == "divergent__" & np$Value == 1, na.rm = TRUE)
    tree_hits <- sum(np$Parameter == "treedepth__" & np$Value >= 13, na.rm = TRUE)
  }
  p03 <- "b_group_fControl:timepoint_ftp03"
  p12 <- "b_group_fControl:timepoint_ftp12"
  if (!all(c(p03, p12) %in% posterior::variables(draws))) {
    stop("Missing interaction coefficients in ", metric, " ", roi)
  }
  a <- draws[, , p03, drop = TRUE]
  b <- draws[, , p12, drop = TRUE]
  contrast_array <- array(
    c(a, b, b - a), dim = c(n_draw, n_chain, 3L),
    dimnames = list(NULL, NULL, c("DID_03-00", "DID_12-00", "DID_12-03"))
  )
  cs <- as.data.frame(posterior::summarise_draws(
    posterior::as_draws_array(contrast_array),
    "mean", "sd", "rhat", "ess_bulk", "ess_tail"
  ))
  cs$metric <- metric
  cs$tract <- roi
  pass <- !any(s$flagged) && is.finite(divergences) && divergences == 0 &&
    is.finite(tree_hits) && tree_hits == 0

  file_tag <- paste0(metric, "_", roi, "_refit8000")
  write.csv(s, file.path(tables_dir, paste0(file_tag, "_all_parameter_diagnostics.csv")), row.names = FALSE)
  write.csv(cs, file.path(tables_dir, paste0(file_tag, "_interaction_diagnostics.csv")), row.names = FALSE)
  summary <- data.frame(
    metric = metric, tract = roi, model_file = model_file,
    chains = n_chain, iter = iter, warmup = warmup, draws_per_chain = n_draw,
    stored_iter = meta_iter, stored_warmup = meta_warmup,
    max_rhat = max(s$rhat, na.rm = TRUE),
    min_ess_bulk = min(s$ess_bulk, na.rm = TRUE),
    min_ess_tail = min(s$ess_tail, na.rm = TRUE),
    flagged_parameters = sum(s$flagged),
    divergences = divergences, tree_hits = tree_hits,
    status = if (pass) "PASS" else "REVIEW"
  )
  cat("  Max R-hat: ", sprintf("%.6f", summary$max_rhat),
      " | min bulk/tail ESS: ", round(summary$min_ess_bulk), "/",
      round(summary$min_ess_tail), " | flagged: ", summary$flagged_parameters,
      " | divergences/tree hits: ", divergences, "/", tree_hits,
      " | ", summary$status, "\n", sep = "")
  summary
}

cat("=== TARGETED FD/FW-FA WHOLE-ROI REFITS ===\n")
cat("Metrics: ", paste(metrics, collapse = ", "), "\n", sep = "")
cat("Chains/iterations/warmup/cores: ", chains, "/", iter, "/", warmup,
    "/", cores, "; seed: ", seed, "\n", sep = "")
cat("FD body_CC: SKIPPED; previously refitted and passed.\n")

for (metric in metrics) {
  spec <- settings[[metric]]
  base <- file.path(analysis_root, metric)
  models_dir <- file.path(base, "models")
  out_base <- file.path(base, "refit_8000")
  out_models <- file.path(out_base, "models")
  out_tables <- file.path(out_base, "tables")
  dir.create(out_models, recursive = TRUE, showWarnings = FALSE)
  dir.create(out_tables, recursive = TRUE, showWarnings = FALSE)
  ledger_file <- file.path(out_tables, paste0(metric, "_refit8000_batch_summary.csv"))
  ledger <- list()

  cat("\n=== ", metric, ": ", length(spec$rois), " ROIs ===\n", sep = "")
  for (i in seq_along(spec$rois)) {
    roi <- spec$rois[[i]]
    basename_stub <- paste0(spec$prefix, roi, "_fullpanel_MRupdate_no1158_agefix")
    old_file <- file.path(models_dir, paste0(basename_stub, ".rds"))
    new_stub <- file.path(out_models, paste0(basename_stub, "_refit8000"))
    new_file <- paste0(new_stub, ".rds")
    cat("\n[", i, "/", length(spec$rois), "] ", metric, " ", roi, "\n", sep = "")

    # Treat an error as a stopped batch, not a silent skip. Already completed
    # fits remain saved and the script can be resumed after investigation.
    if (!file.exists(old_file)) stop("Missing original model: ", old_file)
    original <- readRDS(old_file)
    if (!inherits(original, "brmsfit")) stop("Not a brmsfit: ", old_file)
    if (nrow(original$data) != 530L) stop("Unexpected n in ", old_file)
    expected_y <- if (metric == "FD") "FD_mean" else "FA_fwe_mean"
    required <- c("subject_id", "group_f", "timepoint_f", "age_model_z",
                  "age2_model_z", "sex_binary", "MR_update", expected_y)
    if (!all(required %in% names(original$data))) {
      stop("Missing expected columns in ", old_file, ": ",
           paste(setdiff(required, names(original$data)), collapse = ", "))
    }
    if (any(as.character(original$data$subject_id) == "1158")) {
      stop("Excluded participant 1158 in ", old_file)
    }
    if ("tract" %in% names(original$data) &&
        !identical(unique(as.character(original$data$tract)), roi)) {
      stop("Stored tract label mismatch in ", old_file)
    }

    if (file.exists(new_file)) {
      cat("  Existing refit found; auditing without overwriting.\n")
      refit <- readRDS(new_file)
    } else {
      cat("  Starting fresh refit.\n")
      refit <- update(
        original, chains = chains, iter = iter, warmup = warmup,
        seed = seed, cores = cores,
        control = list(adapt_delta = 0.99, max_treedepth = 13),
        save_pars = brms::save_pars(all = TRUE),
        file = new_stub, file_refit = "always"
      )
      if (!file.exists(new_file)) stop("Refit file not saved: ", new_file)
    }
    if (!inherits(refit, "brmsfit") ||
        !isTRUE(all.equal(original$formula, refit$formula)) ||
        !isTRUE(all.equal(original$data, refit$data)) ||
        !isTRUE(all.equal(original$prior, refit$prior)) ||
        !identical(original$backend, refit$backend)) {
      stop("Scientific specification/data/backend mismatch in ", metric, " ", roi)
    }
    cat("  Formula/data/priors/backend unchanged: TRUE\n")
    row <- audit_fit(refit, metric, roi, new_file, out_tables)
    ledger[[roi]] <- row
    write.csv(do.call(rbind, ledger), ledger_file, row.names = FALSE)
    rm(original, refit)
    invisible(gc(verbose = FALSE))
  }
  cat("\n=== ", metric, " COMPLETE ===\n", sep = "")
  print(do.call(rbind, ledger)[, c("tract", "max_rhat", "min_ess_bulk",
                                  "min_ess_tail", "flagged_parameters", "status")],
        row.names = FALSE)
  cat("Batch summary: ", ledger_file, "\n", sep = "")
}
cat("\n=== ALL REQUESTED REFITS PROCESSED ===\n")
cat("NOTE: No original fit, primary table, figure, or BH-FDR file was modified.\n")
cat("NOTE: Updated posterior contrasts and full-family BH-FDR must be assembled after validation.\n")
