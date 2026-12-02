#!/usr/bin/env Rscript
# Targeted convergence refit: whole-ROI FD, body_CC ONLY.
# Reads the previously fitted brms model and retains its data, formula,
# priors, covariates, seed, control settings, backend, and model structure.
# Saves in a separate directory. NEVER alters the existing 43 model files,
# primary longitudinal tables, or plotted outputs.
#
# Run (from the existing r_brms environment on the cluster):
#   BRMS_CHAINS=4 BRMS_ITER=8000 BRMS_WARMUP=2000 BRMS_CORES=4 \
#     Rscript refit_FD_body_CC_8000.R

suppressPackageStartupMessages({
  library(brms)
  library(posterior)
})

root <- "/path/to/mTBI_Trondheim"
base <- file.path(root, "longitudinal_wholeROI_reanalysis", "FD")

old_file <- file.path(
  base, "models", "brms_fd_body_CC_fullpanel_MRupdate_no1158_agefix.rds"
)

out_base <- file.path(base, "refit_8000")
out_models <- file.path(out_base, "models")
out_tables <- file.path(out_base, "tables")
new_stub <- file.path(
  out_models, "brms_fd_body_CC_fullpanel_MRupdate_no1158_agefix_refit8000"
)
new_file <- paste0(new_stub, ".rds")

get_env_integer <- function(key, default) {
  v <- suppressWarnings(as.integer(Sys.getenv(key, unset = as.character(default))))
  if (is.na(v) || v < 1L) stop("Invalid value for ", key)
  v
}
chains <- get_env_integer("BRMS_CHAINS", 4L)
iter   <- get_env_integer("BRMS_ITER", 8000L)
warmup <- get_env_integer("BRMS_WARMUP", 2000L)
cores  <- get_env_integer("BRMS_CORES", 4L)
seed   <- 2028L

# For this prespecified test, require the exact intended settings.
stopifnot(chains == 4L, iter == 8000L, warmup == 2000L)
stopifnot(warmup < iter, cores <= chains)

if (!file.exists(old_file)) stop("Original fitted model missing: ", old_file)
if (file.exists(new_file)) {
  stop("Refit file already exists; refusing to overwrite: ", new_file)
}

dir.create(out_models, recursive = TRUE, showWarnings = FALSE)
dir.create(out_tables, recursive = TRUE, showWarnings = FALSE)
options(mc.cores = cores)

cat("=== TARGETED WHOLE-ROI FD REFIT: body_CC ===\n")
cat("Original model: ", old_file, "\n", sep = "")
cat("New model:      ", new_file, "\n", sep = "")
cat("Chains: ", chains, "; iterations: ", iter,
    "; warmup: ", warmup, "; cores: ", cores,
    "; seed: ", seed, "\n", sep = "")

original <- readRDS(old_file)
if (!inherits(original, "brmsfit")) stop("Original file is not a brmsfit")
# brms may omit columns not used in the model (e.g. the tract label).
# Identify the ROI from the exact saved-model filename and, if available,
# independently verify the stored tract column. Do not require an unused
# 'tract' field to exist in a brmsfit.
if ("tract" %in% names(original$data) &&
    !identical(unique(as.character(original$data$tract)), "body_CC")) {
  stop("Unexpected tract values in the saved body_CC model")
}
if (nrow(original$data) != 530L) {
  stop("Unexpected FD body_CC sample size; expected 530, got ", nrow(original$data))
}
required <- c("subject_id", "group_f", "timepoint_f", "age_model_z",
              "age2_model_z", "sex_binary", "MR_update", "FD_mean")
if (!all(required %in% names(original$data))) {
  stop("Original model data are missing expected analysis columns")
}
if (any(as.character(original$data$subject_id) == "1158")) {
  stop("Excluded subject 1158 was found in the saved fit")
}

cat("Analysis observations: ", nrow(original$data), "\n", sep = "")
cat("Unique participants: ", length(unique(original$data$subject_id)), "\n", sep = "")
cat("Original model formula:\n")
print(formula(original))
cat("Original model priors:\n")
print(prior_summary(original))

# update.brmsfit reuses the stored model specification and analysis data.
# A fresh filename plus file_refit='always' forces a new sampling run.
# This is a FULL REFIT, not an attempt to extend the previous chains.
cat("\nStarting fresh refit...\n")
refit <- update(
  original,
  chains = chains,
  iter = iter,
  warmup = warmup,
  seed = seed,
  cores = cores,
  control = list(adapt_delta = 0.99, max_treedepth = 13),
  save_pars = brms::save_pars(all = TRUE),
  file = new_stub,
  file_refit = "always"
)

if (!file.exists(new_file)) {
  stop("Refit finished but expected output file was not saved: ", new_file)
}

# Check that the underlying scientific specification and modelling data
# really are unchanged by update(). These must be identical for this to be
# strictly an iteration/warm-up refit.
if (!isTRUE(all.equal(original$formula, refit$formula))) {
  stop("Refit formula differs from the original model")
}
if (!isTRUE(all.equal(original$data, refit$data))) {
  stop("Refit analysis data differ from the original model")
}
if (!isTRUE(all.equal(original$prior, refit$prior))) {
  stop("Refit priors differ from the original model")
}
if (!identical(original$backend, refit$backend)) {
  stop("Refit backend differs from the original model")
}
cat("Formula/data/priors/backend unchanged: TRUE\n")

# Explicit sampling-count audit: inspect the generated draws.
draws <- posterior::as_draws_array(refit)
postwarmup_per_chain <- dim(draws)[1]
actual_chains <- dim(draws)[2]
cat("\n=== VERIFIED SAVED FIT ===\n")
cat("Saved model exists: ", file.exists(new_file), "\n", sep = "")
cat("Posterior draws per chain: ", postwarmup_per_chain, "\n", sep = "")
cat("Number of chains: ", actual_chains, "\n", sep = "")
cat("Total retained draws: ", postwarmup_per_chain * actual_chains, "\n", sep = "")
if (postwarmup_per_chain != iter - warmup || actual_chains != chains) {
  stop("Saved fit has unexpected number of retained posterior draws")
}

# Where supported, also verify stored warmup/iteration sampler metadata.
meta_iter <- NA_integer_
meta_warmup <- NA_integer_
if (methods::is(refit$fit, "stanfit")) {
  meta_iter <- as.integer(refit$fit@sim$iter)
  meta_warmup <- as.integer(refit$fit@sim$warmup)
} else {
  m <- tryCatch(refit$fit$metadata(), error = function(e) NULL)
  if (!is.null(m)) {
    if (!is.null(m$iter_sampling) && !is.null(m$iter_warmup)) {
      meta_iter <- as.integer(m$iter_sampling + m$iter_warmup)
      meta_warmup <- as.integer(m$iter_warmup)
    }
  }
}
cat("Stored total iterations / warmup: ", meta_iter, " / ", meta_warmup, "\n", sep = "")
if (!is.na(meta_iter) && meta_iter != iter) stop("Incorrect stored total iteration count")
if (!is.na(meta_warmup) && meta_warmup != warmup) stop("Incorrect stored warmup count")
if (is.na(meta_iter) || is.na(meta_warmup)) {
  cat("NOTE: Warmup metadata not accessible through this backend; ",
      "verify fit metadata independently.\n", sep = "")
}

cat("\nComputing diagnostics for every posterior parameter...\n")
s <- as.data.frame(posterior::summarise_draws(
  draws, "rhat", "ess_bulk", "ess_tail"
))
s$parameter_type <- ifelse(
  grepl("^r_subject_id|^z_1", s$variable), "Participant random effect",
  ifelse(grepl("^b_|^Intercept$", s$variable), "Fixed effect",
  ifelse(grepl("^sd_", s$variable), "Random-effect SD",
  ifelse(s$variable == "sigma", "Residual SD", "Other"))))

s$flagged <- !is.finite(s$rhat) | !is.finite(s$ess_bulk) |
  !is.finite(s$ess_tail) | s$rhat > 1.01 |
  s$ess_bulk < 400 | s$ess_tail < 400

np <- tryCatch(brms::nuts_params(refit), error = function(e) NULL)
divergences <- NA_integer_
tree_hits <- NA_integer_
if (!is.null(np) && all(c("Parameter", "Value") %in% names(np))) {
  divergences <- sum(np$Parameter == "divergent__" & np$Value == 1, na.rm = TRUE)
  tree_hits <- sum(np$Parameter == "treedepth__" & np$Value >= 13, na.rm = TRUE)
}

cat("\n=== OVERALL CONVERGENCE ===\n")
cat("Maximum R-hat: ", max(s$rhat, na.rm = TRUE), "\n", sep = "")
cat("Minimum bulk ESS: ", min(s$ess_bulk, na.rm = TRUE), "\n", sep = "")
cat("Minimum tail ESS: ", min(s$ess_tail, na.rm = TRUE), "\n", sep = "")
cat("Flagged parameters (R-hat > 1.01, ESS < 400, or missing): ",
    sum(s$flagged), "\n", sep = "")
cat("Divergences: ", divergences, "\n", sep = "")
cat("Maximum tree-depth hits: ", tree_hits, "\n", sep = "")

cat("\n=== FLAGGED PARAMETERS (if any) ===\n")
if (any(s$flagged)) {
  print(s[s$flagged, c("variable", "parameter_type", "rhat",
                          "ess_bulk", "ess_tail")], row.names = FALSE)
} else {
  cat("None\n")
}

p03 <- "b_group_fControl:timepoint_ftp03"
p12 <- "b_group_fControl:timepoint_ftp12"
if (!all(c(p03, p12) %in% posterior::variables(draws))) {
  stop("Group-by-time interaction parameters missing")
}

# Preserve chains for diagnostic checks of all three contrasts.
x03 <- draws[, , p03, drop = TRUE]
x12 <- draws[, , p12, drop = TRUE]
xder <- x12 - x03
combined <- array(
  c(x03, x12, xder),
  dim = c(postwarmup_per_chain, actual_chains, 3L),
  dimnames = list(NULL, NULL, c("DID_03-00", "DID_12-00", "DID_12-03"))
)
cs <- as.data.frame(posterior::summarise_draws(
  posterior::as_draws_array(combined),
  "mean", "sd", "rhat", "ess_bulk", "ess_tail"
))
cat("\n=== INTERACTION-CONTRAST DIAGNOSTICS ===\n")
print(cs, row.names = FALSE)

write.csv(s, file.path(out_tables, "FD_body_CC_refit8000_all_parameter_diagnostics.csv"),
          row.names = FALSE)
write.csv(cs, file.path(out_tables, "FD_body_CC_refit8000_interaction_diagnostics.csv"),
          row.names = FALSE)

all_pass <- !any(s$flagged) &&
  !is.na(divergences) && divergences == 0 &&
  !is.na(tree_hits) && tree_hits == 0
cat("\n=== FINAL STATUS ===\n")
cat(if (all_pass) "PASS: all parameters and sampler diagnostics meet thresholds\n"
    else "REVIEW: one or more convergence/sampler diagnostics remain flagged\n")
cat("Original model and original summary tables remain unchanged.\n")
cat("New files are under: ", out_base, "\n", sep = "")
