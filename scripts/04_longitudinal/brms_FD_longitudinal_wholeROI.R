#!/usr/bin/env Rscript
# WHOLE-ROI LONGITUDINAL REANALYSIS (2026-11)
# Input: full anatomical ROI means, NO group-effect-selected threshold masks.
# Existing model, covariates, priors, contrasts and plotting/output machinery retained.
# Outputs isolated under longitudinal_wholeROI_reanalysis/FD.
# NOTE: Significance testing/BH-FDR and Table S6 assembly occur downstream,
# NOT in this R script; do not interpret raw posterior tail probabilities as q-values.

suppressPackageStartupMessages({
  library(tidyverse)
  library(brms)
  library(emmeans)
  library(posterior)
})

# ==========================================================
# SENSITIVITY ANALYSIS: Longitudinal FD model per tract,
# FULL-PANEL VERSION (no complete-case restriction)
# MR_update / no1158 / corrected raw-age scaling / safer DID
#
# This is a sensitivity-analysis variant of
# brms_fd_longitudinal_MRupdate_no1158_agefix.R.
#
# DIFFERENCE FROM THE PRIMARY (COMPLETE-CASE) SCRIPT:
#   The primary script (a) reads covariates from
#   design_matrix_<TP>_common_subjects_FD_v2.csv files, which are
#   themselves pre-filtered upstream to the complete-case subject
#   set, and (b) additionally enforces "true common subjects after
#   merge" via an explicit filter on n_tp == 3 before modelling.
#
#   This script (a) reads covariates from the non-restricted
#   design_matrix_<TP>_modelarray_exluded_FD_v2.csv files instead
#   (the same files used by the cross-sectional ModelArray
#   pipeline, containing the full per-timepoint sample), and
#   (b) REMOVES the "true common subjects" filter entirely. All
#   participants with imaging at >=1 time point contribute to
#   model fitting via the (1 | subject_id) random intercept and
#   brms's native handling of unbalanced panels.
#
#   All other aspects of the model (formula, priors, age-scaling
#   procedure, DID contrast definitions, FDR correction) are
#   UNCHANGED from the primary script.
#
#   Outputs are written to a separate "fullpanel_sensitivity"
#   directory tree and tagged with a "_fullpanel" file suffix, so
#   they never overwrite the primary complete-case outputs.
#
# Main model (unchanged from primary):
#   FD_mean ~ group_f * timepoint_f +
#             age_model_z + age2_model_z + sex_binary + MR_update +
#             (1 | subject_id)
#
# Run:
#   Rscript brms_fd_longitudinal_MRupdate_no1158_agefix_fullpanel.R
#
# Optional command-line arguments:
#   --template-root /path/to/mTBI_Trondheim
#   --base /path/to/longitudinal_fd_masks_byTP_common_MRupdate_no1158/fullpanel_sensitivity
#   --fd_long /path/to/fd_means_alltracts_long_fullpanel_MRupdate_no1158.csv
#   --design_00 /path/to/design_matrix_00admission_modelarray_exluded_FD_v2.csv
#   --design_03 /path/to/design_matrix_03months_modelarray_exluded_FD_v2.csv
#   --design_12 /path/to/design_matrix_12months_modelarray_exluded_FD_v2.csv
#   --age_00 /path/to/original_covariates_00admission.csv
#   --age_03 /path/to/original_covariates_03months.csv
#   --age_12 /path/to/original_covariates_12months.csv
#
# Optional environment variables:
#   BRMS_CHAINS=4 BRMS_ITER=4000 BRMS_WARMUP=1000 BRMS_CORES=4
# ==========================================================

args <- commandArgs(trailingOnly = TRUE)

get_arg <- function(flag, default = NULL) {
  idx <- which(args == flag)
  if (length(idx) == 0) return(default)
  if (idx == length(args)) stop("Missing value after ", flag)
  args[idx + 1]
}

# ----------------- PATHS ----------------------------------------------------
TEMPLATE_ROOT_DEFAULT <- "/path/to/mTBI_Trondheim"
TEMPLATE_ROOT <- get_arg(
  "--template-root",
  Sys.getenv("TEMPLATE_ROOT", unset = TEMPLATE_ROOT_DEFAULT)
)

PRIMARY_BASE_DEFAULT <- file.path(TEMPLATE_ROOT, "longitudinal_fd_masks_byTP_common_MRupdate_no1158")
PRIMARY_BASE <- Sys.getenv("LONG_FD_BASE", unset = PRIMARY_BASE_DEFAULT)

# Sensitivity-analysis output root: kept entirely separate from the
# primary complete-case script's "models" / "tables" / "plots" folders.
BASE_DEFAULT <- file.path(TEMPLATE_ROOT, "longitudinal_wholeROI_reanalysis", "FD")
BASE <- get_arg(
  "--base",
  Sys.getenv("LONG_FD_BASE_FULLPANEL", unset = BASE_DEFAULT)
)

FD_LONG <- get_arg(
  "--fd_long",
  Sys.getenv(
    "FD_LONG",
    unset = file.path(TEMPLATE_ROOT, "longitudinal_wholeROI_reanalysis_inputs", "wholeROI_FD_longitudinal_input.csv")
  )
)

TP_LEVELS <- c("00-admission", "03-months", "12-months")
TP_SAFE_LEVELS <- c("tp00", "tp03", "tp12")
TP_SAFE_LABELS <- c(
  "tp00" = "72 hours",
  "tp03" = "3 months",
  "tp12" = "12 months"
)

tp_to_safe <- function(x) {
  recode(
    as.character(x),
    "00-admission" = "tp00",
    "03-months" = "tp03",
    "12-months" = "tp12",
    .default = as.character(x)
  )
}

EXCLUDE_IDS <- c("1158")
INCLUDE_MR_UPDATE <- TRUE
THR <- 0.20

# --------------------------------------------------------------
# SENSITIVITY-ANALYSIS CHANGE (vs. primary complete-case script):
#
#   The primary script's DESIGN_00/03/12 default paths point at
#   design_matrix_<TP>_common_subjects_FD_v2.csv, which are
#   pre-filtered upstream to the complete-case subject set.
#
#   Defaults here instead point at
#   design_matrix_<TP>_modelarray_exluded_FD_v2.csv -- the same
#   design-matrix files used by the cross-sectional ModelArray
#   pipeline, containing the full per-timepoint sample (no
#   cross-timepoint restriction).
# --------------------------------------------------------------
DESIGN_00 <- get_arg(
  "--design_00",
  Sys.getenv(
    "DESIGN_00",
    unset = file.path(TEMPLATE_ROOT, "00-admission", "template_space", "fod_template",
                      "design_matrix_00admission_modelarray_excluded_FD_v2.csv")
  )
)
DESIGN_03 <- get_arg(
  "--design_03",
  Sys.getenv(
    "DESIGN_03",
    unset = file.path(TEMPLATE_ROOT, "03-months", "template_space", "fod_template",
                      "design_matrix_03months_modelarray_excluded_FD_v2.csv")
  )
)
DESIGN_12 <- get_arg(
  "--design_12",
  Sys.getenv(
    "DESIGN_12",
    unset = file.path(TEMPLATE_ROOT, "12-months", "template_space", "fod_template",
                      "design_matrix_12months_modelarray_excluded_FD_v2.csv")
  )
)

COV_FILES <- c(
  "00-admission" = DESIGN_00,
  "03-months" = DESIGN_03,
  "12-months" = DESIGN_12
)

# Raw age files (UNCHANGED from primary script -- not "common_subjects" files).
AGE_00 <- get_arg(
  "--age_00",
  Sys.getenv(
    "AGE_00",
    unset = file.path(TEMPLATE_ROOT, "00-admission", "template_space", "fod_template",
                      "original_covariates_00admission.csv")
  )
)
AGE_03 <- get_arg(
  "--age_03",
  Sys.getenv(
    "AGE_03",
    unset = file.path(TEMPLATE_ROOT, "03-months", "template_space", "fod_template",
                      "original_covariates_03months.csv")
  )
)
AGE_12 <- get_arg(
  "--age_12",
  Sys.getenv(
    "AGE_12",
    unset = file.path(TEMPLATE_ROOT, "12-months", "template_space", "fod_template",
                      "original_covariates_12months.csv")
  )
)

AGE_FILES <- c(
  "00-admission" = AGE_00,
  "03-months" = AGE_03,
  "12-months" = AGE_12
)

AGE_COLS <- c(
  "00-admission" = "age_00admission",
  "03-months" = "age_03months",
  "12-months" = "age_12months"
)

dir.create(file.path(BASE, "models"), showWarnings = FALSE, recursive = TRUE)
dir.create(file.path(BASE, "tables"), showWarnings = FALSE, recursive = TRUE)
dir.create(file.path(BASE, "plots"),  showWarnings = FALSE, recursive = TRUE)

# ----------------- MODEL CONTROL (UNCHANGED) --------------------------------
pri <- c(
  prior(normal(0, 0.5), class = "b"),
  prior(exponential(1), class = "sd"),
  prior(exponential(1), class = "sigma")
)

ctrl <- list(adapt_delta = 0.99, max_treedepth = 13)
sp   <- save_pars(all = TRUE)

MIN_ROWS      <- 9
MIN_TP_LEVELS <- 2

CHAINS <- as.integer(Sys.getenv("BRMS_CHAINS", unset = "4"))
ITER   <- as.integer(Sys.getenv("BRMS_ITER",   unset = "4000"))
WARMUP <- as.integer(Sys.getenv("BRMS_WARMUP", unset = "1000"))
SEED   <- as.integer(Sys.getenv("BRMS_SEED",   unset = "2028"))
CORES  <- as.integer(Sys.getenv("BRMS_CORES",  unset = as.character(min(CHAINS, 4))))

options(mc.cores = CORES)

# ----------------- Helpers (UNCHANGED from primary script) -----------------
normalise_subject_id <- function(x) {
  x <- as.character(x)
  x <- basename(x)
  x <- str_remove(x, "\\.mif$")
  x <- str_remove(x, "\\.nii\\.gz$")
  x <- str_remove(x, "_FD$")
  x <- str_remove(x, "_fd$")
  x <- str_remove(x, "_FA$")
  x <- str_remove(x, "_fa$")
  x <- str_remove(x, "\\.0$")
  x <- str_trim(x)
  x
}

ensure_subject_id <- function(df) {
  if ("subject_id" %in% names(df)) {
    df <- df %>% mutate(subject_id = normalise_subject_id(subject_id))
    return(df)
  }

  if ("source_file" %in% names(df)) {
    df <- df %>% mutate(subject_id = normalise_subject_id(source_file))
    return(df)
  }

  stop("Could not find subject_id or source_file column in design matrix.")
}

sex_to_binary <- function(x) {
  if (is.numeric(x)) {
    ux <- sort(unique(x[!is.na(x)]))
    if (all(ux %in% c(0, 1))) {
      return(as.integer(x))
    }
    if (all(ux %in% c(1, 2))) {
      return(ifelse(x == 1, 1L, ifelse(x == 2, 0L, NA_integer_)))
    }
    return(as.integer(x))
  }

  xl <- str_to_lower(as.character(x))
  case_when(
    xl %in% c("m", "male", "1") ~ 1L,
    xl %in% c("f", "female", "0", "2") ~ 0L,
    TRUE ~ suppressWarnings(as.integer(x))
  )
}

read_design <- function(path, tp) {
  if (!file.exists(path)) {
    stop("Design matrix not found for ", tp, ": ", path)
  }

  d <- read_csv(path, show_col_types = FALSE) %>%
    ensure_subject_id() %>%
    mutate(timepoint = tp)

  if (!"group" %in% names(d)) {
    if ("groups" %in% names(d)) {
      d <- d %>% rename(group = groups)
    } else {
      stop("Design matrix must contain group or groups: ", path)
    }
  }

  if (!"sex_binary" %in% names(d)) {
    if ("sex" %in% names(d)) {
      d <- d %>% mutate(sex_binary = sex_to_binary(sex))
    } else {
      stop("Design matrix must contain sex_binary or sex: ", path)
    }
  }

  if (!"MR_update" %in% names(d)) {
    mr_alt <- intersect(c("mr_update", "MRI_update", "MRupdate", "mri_update"), names(d))
    if (length(mr_alt) > 0) {
      d <- d %>% mutate(MR_update = .data[[mr_alt[1]]])
    } else {
      stop("Design matrix must contain MR_update: ", path)
    }
  }

  if (!"age_z" %in% names(d)) {
    d$age_z <- NA_real_
  }
  if (!"age2_z" %in% names(d)) {
    d$age2_z <- NA_real_
  }

  d %>%
    transmute(
      subject_id = as.character(subject_id),
      timepoint = as.character(timepoint),
      group = as.numeric(group),
      age_z_original = suppressWarnings(as.numeric(age_z)),
      age2_z_original = suppressWarnings(as.numeric(age2_z)),
      sex_binary = as.integer(sex_binary),
      MR_update = as.numeric(MR_update)
    ) %>%
    filter(!(subject_id %in% EXCLUDE_IDS))
}

read_raw_age_file <- function(path, tp, age_col) {
  if (!file.exists(path)) {
    stop("Raw age file not found for ", tp, ": ", path,
         "\nUse --age_00 / --age_03 / --age_12 if these files are elsewhere.")
  }

  d <- read_csv(path, show_col_types = FALSE)

  if (!"idnr" %in% names(d)) {
    stop("Raw age file for ", tp, " must contain idnr: ", path)
  }

  if (!age_col %in% names(d)) {
    stop("Raw age file for ", tp, " must contain ", age_col, ": ", path)
  }

  d %>%
    transmute(
      subject_id = normalise_subject_id(idnr),
      timepoint = tp,
      raw_age_at_scan = as.numeric(.data[[age_col]]),
      raw_age_source_file = basename(path),
      raw_age_source_column = age_col
    ) %>%
    filter(!(subject_id %in% EXCLUDE_IDS))
}

build_age_model_covariates <- function(cov_df) {
  d <- cov_df %>% distinct(subject_id, timepoint, .keep_all = TRUE)

  base_ctrl <- d %>%
    filter(timepoint == "00-admission", group == 1) %>%
    drop_na(raw_age_at_scan)

  if (nrow(base_ctrl) < 5) {
    stop("Too few 00-admission controls with raw age to build age scaling: n=", nrow(base_ctrl))
  }

  age_mean <- mean(base_ctrl$raw_age_at_scan, na.rm = TRUE)
  age_sd   <- sd(base_ctrl$raw_age_at_scan, na.rm = TRUE)

  if (!is.finite(age_sd) || age_sd <= 0) {
    stop("Invalid 00-admission control raw-age SD.")
  }

  d <- d %>%
    mutate(age_model_z = (raw_age_at_scan - age_mean) / age_sd)

  base_ctrl2 <- d %>%
    filter(timepoint == "00-admission", group == 1) %>%
    drop_na(age_model_z) %>%
    mutate(age_model_z_sq = age_model_z^2)

  age2_lm <- lm(age_model_z_sq ~ age_model_z, data = base_ctrl2)

  d <- d %>%
    mutate(
      age_model_z_sq = age_model_z^2,
      age2_model_orth_raw = age_model_z_sq -
        (coef(age2_lm)[["(Intercept)"]] + coef(age2_lm)[["age_model_z"]] * age_model_z)
    )

  base_ctrl_age2 <- d %>%
    filter(timepoint == "00-admission", group == 1) %>%
    drop_na(age2_model_orth_raw)

  age2_mean <- mean(base_ctrl_age2$age2_model_orth_raw, na.rm = TRUE)
  age2_sd   <- sd(base_ctrl_age2$age2_model_orth_raw, na.rm = TRUE)

  if (!is.finite(age2_sd) || age2_sd <= 0) {
    stop("Invalid 00-admission control orthogonal age2 SD.")
  }

  d <- d %>%
    mutate(age2_model_z = (age2_model_orth_raw - age2_mean) / age2_sd)

  audit <- tibble(
    item = c(
      "raw_age_baseline_control_n",
      "raw_age_baseline_control_mean",
      "raw_age_baseline_control_sd",
      "age2_orth_baseline_control_mean",
      "age2_orth_baseline_control_sd",
      "age2_orth_intercept",
      "age2_orth_age_slope"
    ),
    value = c(
      nrow(base_ctrl),
      age_mean,
      age_sd,
      age2_mean,
      age2_sd,
      coef(age2_lm)[["(Intercept)"]],
      coef(age2_lm)[["age_model_z"]]
    )
  )

  original_diag <- d %>%
    select(subject_id, timepoint, age_z_original, age_model_z) %>%
    pivot_wider(
      id_cols = subject_id,
      names_from = timepoint,
      values_from = c(age_z_original, age_model_z)
    )

  add_delta <- function(dat, prefix, tp) {
    b <- paste0(prefix, "_00-admission")
    f <- paste0(prefix, "_", tp)

    if (!all(c(b, f) %in% names(dat))) {
      return(tibble(item = character(), value = numeric()))
    }

    delta <- dat[[f]] - dat[[b]]

    tibble(
      item = c(
        paste0(prefix, "_delta_", tp, "_minus_baseline_mean"),
        paste0(prefix, "_delta_", tp, "_minus_baseline_median")
      ),
      value = c(mean(delta, na.rm = TRUE), median(delta, na.rm = TRUE))
    )
  }

  audit <- bind_rows(
    audit,
    add_delta(original_diag, "age_z_original", "03-months"),
    add_delta(original_diag, "age_z_original", "12-months"),
    add_delta(original_diag, "age_model_z", "03-months"),
    add_delta(original_diag, "age_model_z", "12-months")
  )

  list(cov = d, audit = audit)
}

normalise_ci <- function(df) {
  lower_candidates <- c("lower.CL", "lower.HPD", "asymp.LCL", "LCL", "lower", "2.5%")
  upper_candidates <- c("upper.CL", "upper.HPD", "asymp.UCL", "UCL", "upper", "97.5%")

  low_col <- intersect(lower_candidates, names(df))
  upp_col <- intersect(upper_candidates, names(df))

  if (length(low_col) == 0 || length(upp_col) == 0) {
    stop("Could not find CI columns in emmeans output. Columns were: ",
         paste(names(df), collapse = ", "))
  }

  df %>% mutate(lcl = .data[[low_col[1]]], ucl = .data[[upp_col[1]]])
}

get_model_diagnostics <- function(fit, tract) {
  draws_sum <- posterior::summarise_draws(
    posterior::as_draws_df(fit),
    "rhat", "ess_bulk", "ess_tail"
  )

  max_rhat <- suppressWarnings(max(draws_sum$rhat, na.rm = TRUE))
  min_ess_bulk <- suppressWarnings(min(draws_sum$ess_bulk, na.rm = TRUE))
  min_ess_tail <- suppressWarnings(min(draws_sum$ess_tail, na.rm = TRUE))

  np <- tryCatch(nuts_params(fit), error = function(e) NULL)

  n_divergent <- NA_integer_
  n_max_treedepth <- NA_integer_

  if (!is.null(np)) {
    if (all(c("Parameter", "Value") %in% names(np))) {
      n_divergent <- sum(np$Parameter == "divergent__" & np$Value == 1, na.rm = TRUE)
      n_max_treedepth <- sum(np$Parameter == "treedepth__" & np$Value >= ctrl$max_treedepth, na.rm = TRUE)
    }
  }

  tibble(
    tract = tract,
    max_rhat = max_rhat,
    min_ess_bulk = min_ess_bulk,
    min_ess_tail = min_ess_tail,
    n_divergent = n_divergent,
    n_max_treedepth = n_max_treedepth
  )
}

get_draw_col <- function(draws, name) {
  if (name %in% names(draws)) {
    return(name)
  }

  alt <- make.names(name)
  if (alt %in% names(draws)) {
    return(alt)
  }

  hit <- names(draws)[names(draws) == name | names(draws) == alt]
  if (length(hit) > 0) {
    return(hit[1])
  }

  stop(
    "Could not find posterior draw column: ", name,
    "\nAvailable b_ columns include:\n",
    paste(head(names(draws)[str_detect(names(draws), "^b_")], 80), collapse = "\n")
  )
}

posterior_did_probs <- function(fit, tract) {
  draws <- posterior::as_draws_df(fit)

  col_03 <- get_draw_col(draws, "b_group_fControl:timepoint_ftp03")
  col_12 <- get_draw_col(draws, "b_group_fControl:timepoint_ftp12")

  did_03_00 <- draws[[col_03]]
  did_12_00 <- draws[[col_12]]
  did_12_03 <- did_12_00 - did_03_00

  tibble(
    tract = tract,
    contrast = c("DID_03-00", "DID_12-03", "DID_12-00"),
    posterior_mean = c(mean(did_03_00), mean(did_12_03), mean(did_12_00)),
    posterior_median = c(median(did_03_00), median(did_12_03), median(did_12_00)),
    posterior_prob_gt0 = c(mean(did_03_00 > 0), mean(did_12_03 > 0), mean(did_12_00 > 0)),
    posterior_prob_lt0 = c(mean(did_03_00 < 0), mean(did_12_03 < 0), mean(did_12_00 < 0))
  ) %>%
    mutate(posterior_prob_direction = pmax(posterior_prob_gt0, posterior_prob_lt0))
}

# ----------------- Load data ------------------------------------------------
cat("=== PATHS (FULL-PANEL SENSITIVITY ANALYSIS) ===\n")
cat("TEMPLATE_ROOT:", TEMPLATE_ROOT, "\n")
cat("BASE:", BASE, "\n")
cat("FD_LONG:", FD_LONG, "\n")
cat("DESIGN_00:", DESIGN_00, "\n")
cat("DESIGN_03:", DESIGN_03, "\n")
cat("DESIGN_12:", DESIGN_12, "\n")
cat("AGE_00:", AGE_FILES[["00-admission"]], "\n")
cat("AGE_03:", AGE_FILES[["03-months"]], "\n")
cat("AGE_12:", AGE_FILES[["12-months"]], "\n")
cat("MR_update covariate included:", INCLUDE_MR_UPDATE, "\n")
cat("=============\n")

if (!file.exists(FD_LONG)) {
  stop("FD long table not found: ", FD_LONG,
       "\nRun build_wholeROI_longitudinal_inputs.py first or pass --fd_long.")
}

for (tp in names(COV_FILES)) {
  if (!file.exists(COV_FILES[[tp]])) {
    stop("Covariate/design file not found for ", tp, ": ", COV_FILES[[tp]])
  }
}

for (tp in names(AGE_FILES)) {
  if (!file.exists(AGE_FILES[[tp]])) {
    stop("Raw age file not found for ", tp, ": ", AGE_FILES[[tp]])
  }
}

fd <- read_csv(FD_LONG, show_col_types = FALSE) %>%
  rename(tract = roi, FD_mean = value) %>%
  select(subject_id, timepoint, tract, FD_mean) %>%
  mutate(
    subject_id = normalise_subject_id(subject_id),
    timepoint = as.character(timepoint),
    tract = as.character(tract),
    FD_mean = as.numeric(FD_mean)
  ) %>%
  filter(!(subject_id %in% EXCLUDE_IDS))

req_fd <- c("subject_id", "timepoint", "tract", "FD_mean")
missing_fd <- setdiff(req_fd, names(fd))
if (length(missing_fd) > 0) {
  stop("FD_LONG missing columns: ", paste(missing_fd, collapse = ", "))
}

cat("\n=== DIAGNOSTIC: fd (raw FD measurements from FD_LONG) ===\n")
print(fd %>% distinct(subject_id, timepoint) %>% count(timepoint, name = "n_subjects_with_fd_data"))
cat("Unique subjects in fd (any tract, any timepoint):", n_distinct(fd$subject_id), "\n")
n_tp_per_subj_fd <- fd %>% distinct(subject_id, timepoint) %>% count(subject_id, name = "n_tp")
cat("Of those, with data at exactly 1/2/3 timepoints:",
    sum(n_tp_per_subj_fd$n_tp == 1), "/",
    sum(n_tp_per_subj_fd$n_tp == 2), "/",
    sum(n_tp_per_subj_fd$n_tp == 3), "\n")
cat("===========================================================\n\n")

cov_basic <- imap_dfr(COV_FILES, ~{
  message("Reading covariates for ", .y, ": ", .x)
  read_design(.x, .y)
})

cat("\n=== DIAGNOSTIC: cov_basic (from COV_FILES / design matrices) ===\n")
print(cov_basic %>% count(timepoint, group, name = "n"))
cat("Unique subjects in cov_basic:", n_distinct(cov_basic$subject_id), "\n")
cat("==========================================================\n\n")

age_long <- imap_dfr(AGE_FILES, ~{
  tp <- .y
  message("Reading raw age for ", tp, ": ", .x)
  read_raw_age_file(.x, tp = tp, age_col = AGE_COLS[[tp]])
})

cat("\n=== DIAGNOSTIC: age_long (from AGE_FILES / original_covariates) ===\n")
print(age_long %>% count(timepoint, name = "n"))
cat("Unique subjects in age_long:", n_distinct(age_long$subject_id), "\n")
cat("=============================================================\n\n")

cov <- cov_basic %>%
  left_join(age_long, by = c("subject_id", "timepoint"))

cat("\n=== DIAGNOSTIC: cov after left_join(cov_basic, age_long) ===\n")
print(cov %>% count(timepoint, name = "n_rows"))
cat("Rows with raw_age_at_scan == NA (age file had no match) by timepoint:\n")
print(cov %>% filter(is.na(raw_age_at_scan)) %>% count(timepoint, name = "n_missing_age"))
cat("========================================================\n\n")

if (any(is.na(cov$raw_age_at_scan))) {
  missing_age <- cov %>%
    filter(is.na(raw_age_at_scan)) %>%
    distinct(subject_id, timepoint)

  warning("Missing raw age for ", nrow(missing_age), " subject-timepoint rows. These will be dropped by models.")

  write_csv(
    missing_age,
    file.path(BASE, "tables", "missing_raw_age_subject_timepoints_FD_fullpanel.csv")
  )
}

age_cov <- build_age_model_covariates(cov)
cov <- age_cov$cov

write_csv(
  age_cov$audit,
  file.path(BASE, "tables", "age_covariate_scaling_audit_FD_fullpanel.csv")
)

write_csv(
  cov,
  file.path(BASE, "tables", "covariates_FD_fullpanel_with_age_model_z.csv")
)

# ----------------- Build analysis dataframe --------------------------------
dat <- fd %>%
  inner_join(cov, by = c("subject_id", "timepoint")) %>%
  mutate(
    timepoint = factor(timepoint, levels = TP_LEVELS),
    timepoint_f = factor(tp_to_safe(timepoint), levels = TP_SAFE_LEVELS),
    group = as.numeric(group),
    group_f = factor(ifelse(group == -1, "TBI", "Control"), levels = c("TBI", "Control")),
    sex_binary = as.integer(sex_binary),
    MR_update = as.numeric(MR_update),
    age_model_z = as.numeric(age_model_z),
    age2_model_z = as.numeric(age2_model_z),
    FD_mean = as.numeric(FD_mean)
  ) %>%
  filter(!is.na(timepoint), !is.na(timepoint_f), !(subject_id %in% EXCLUDE_IDS))

cat("\n=== DIAGNOSTIC: dat immediately after fd %>% inner_join(cov, ...) ===\n")
n_tp_per_subj_dat <- dat %>% distinct(subject_id, timepoint) %>% count(subject_id, name = "n_tp")
cat("Of", n_distinct(dat$subject_id), "unique subjects in dat, with data at exactly 1/2/3 timepoints:",
    sum(n_tp_per_subj_dat$n_tp == 1), "/",
    sum(n_tp_per_subj_dat$n_tp == 2), "/",
    sum(n_tp_per_subj_dat$n_tp == 3), "\n")
cat("=====================================================================\n\n")

# --------------------------------------------------------------
# SENSITIVITY-ANALYSIS CHANGE (vs. primary complete-case script):
#
#   The primary script enforces "TRUE common subjects across all 3
#   timepoints after merge" here, via:
#
#     common_ids <- dat %>%
#       distinct(subject_id, timepoint) %>%
#       count(subject_id, name = "n_tp") %>%
#       filter(n_tp == length(TP_LEVELS)) %>%
#       pull(subject_id)
#     dat <- dat %>% filter(subject_id %in% common_ids)
#
#   That filter is intentionally REMOVED here. All subjects with
#   data at >=1 time point are retained; brms's (1 | subject_id)
#   random intercept and the per-tract MIN_TP_LEVELS check below
#   handle the resulting unbalanced panel.
# --------------------------------------------------------------

# WHOLE-ROI INPUT SAFETY CHECK: catch unintended cohort shifts or missing ROI data.
key_audit <- dat %>% distinct(subject_id, timepoint, tract)
expected_tp_n <- c("00-admission" = 194L, "03-months" = 168L, "12-months" = 168L)
actual_tp_n <- dat %>% distinct(subject_id, timepoint) %>% count(timepoint)
for (tp in names(expected_tp_n)) {
  n_actual <- actual_tp_n$n[as.character(actual_tp_n$timepoint) == tp]
  if (length(n_actual) != 1L || n_actual != expected_tp_n[[tp]]) {
    stop("Unexpected whole-ROI participant count at ", tp, ": ", paste(n_actual, collapse=","))
  }
}
if (nrow(dat) != 22790L || n_distinct(dat$tract) != 43L || nrow(key_audit) != nrow(dat)) {
  stop("Whole-ROI input validation failed: expected 22790 unique ROI rows across 43 ROIs; got ", nrow(dat))
}
if (anyNA(dat[, c("group", "age_model_z", "age2_model_z", "sex_binary", "MR_update")])) {
  stop("Whole-ROI model covariates contain missing values after merge")
}
cat("WHOLE-ROI cohort/coverage validation PASS (530 participant-visits x 43 ROIs).\n")

cat("\n=== FULL-PANEL SAMPLE COMPOSITION ===\n")
cat("Subjects with data at exactly 1 time point:", sum(n_tp_per_subj_dat$n_tp == 1), "\n")
cat("Subjects with data at exactly 2 time points:", sum(n_tp_per_subj_dat$n_tp == 2), "\n")
cat("Subjects with data at all 3 time points (complete case):", sum(n_tp_per_subj_dat$n_tp == 3), "\n")
cat("Total unique subjects in full-panel analysis:", n_distinct(dat$subject_id), "\n")
cat("======================================\n\n")

cat(sprintf("Rows: %d | Tracts: %d | Subjects: %d (full panel, unbalanced across %d TPs)\n",
            nrow(dat), n_distinct(dat$tract), n_distinct(dat$subject_id), length(TP_LEVELS)))

cat("Group counts:\n")
print(dat %>% distinct(subject_id, group_f) %>% count(group_f))

cat("\nMR_update counts by timepoint:\n")
print(dat %>% distinct(subject_id, timepoint, MR_update) %>% count(timepoint, MR_update))

cat("\nAge model z summary by timepoint:\n")
print(dat %>% distinct(subject_id, timepoint, age_model_z, age2_model_z) %>%
        group_by(timepoint) %>%
        summarise(
          n = n(),
          mean_age_model_z = mean(age_model_z, na.rm = TRUE),
          sd_age_model_z = sd(age_model_z, na.rm = TRUE),
          mean_age2_model_z = mean(age2_model_z, na.rm = TRUE),
          sd_age2_model_z = sd(age2_model_z, na.rm = TRUE),
          .groups = "drop"
        ))

write_csv(
  dat,
  file.path(BASE, "tables", "analysis_data_fd_fullpanel_MRupdate_no1158_agefix.csv")
)

coverage <- dat %>%
  group_by(tract) %>%
  summarise(
    n_rows = n(),
    n_subj = n_distinct(subject_id),
    n_tp = n_distinct(timepoint),
    .groups = "drop"
  ) %>%
  arrange(n_rows)

write_csv(
  coverage,
  file.path(BASE, "tables", "coverage_by_tract_FD_fullpanel_MRupdate_no1158_agefix.csv")
)

tracts <- sort(unique(dat$tract))
all_summ <- list()
all_diag <- list()
all_prob <- list()

# ----------------- Fit per-tract models -------------------------------------
for (tr in tracts) {
  cat("\n=== ", tr, " (full-panel sensitivity) ===\n", sep = "")

  d <- dat %>%
    filter(tract == tr) %>%
    drop_na(FD_mean, group, timepoint_f, age_model_z, age2_model_z, sex_binary, MR_update)

  if (nrow(d) < MIN_ROWS || n_distinct(d$timepoint_f) < MIN_TP_LEVELS) {
    cat("  -> too few rows/timepoints (rows:", nrow(d), "), skipping\n")
    next
  }

  if (n_distinct(d$group_f) < 2) {
    cat("  -> only one group represented, skipping\n")
    next
  }

  form <- if (INCLUDE_MR_UPDATE) {
    bf(FD_mean ~ group_f * timepoint_f + age_model_z + age2_model_z + sex_binary + MR_update + (1 | subject_id))
  } else {
    bf(FD_mean ~ group_f * timepoint_f + age_model_z + age2_model_z + sex_binary + (1 | subject_id))
  }

  fitfile <- file.path(BASE, "models", paste0("brms_fd_", tr, "_fullpanel_MRupdate_no1158_agefix"))

  fit <- brm(
    formula = form,
    data = d,
    family = gaussian(),
    prior = pri,
    control = ctrl,
    save_pars = sp,
    chains = CHAINS,
    iter = ITER,
    warmup = WARMUP,
    seed = SEED,
    cores = CORES,
    file = fitfile,
    file_refit = "on_change"
  )

  diag_df <- get_model_diagnostics(fit, tr)
  all_diag[[tr]] <- diag_df

  write_csv(
    diag_df,
    file.path(BASE, "tables", paste0("diagnostics_FD_", tr, "_fullpanel_MRupdate_no1158_agefix.csv"))
  )

  emm_gt <- emmeans(fit, ~ group_f * timepoint_f)
  emm_df <- as.data.frame(emm_gt, infer = c(TRUE, TRUE)) %>%
    normalise_ci() %>%
    mutate(
      tract = tr,
      timepoint_label = TP_SAFE_LABELS[as.character(timepoint_f)]
    )

  write_csv(
    emm_df,
    file.path(BASE, "tables", paste0("emm_FD_", tr, "_fullpanel_MRupdate_no1158_agefix.csv"))
  )

  emm_by_tp <- emmeans(fit, ~ group_f | timepoint_f)
  group_diff <- contrast(emm_by_tp, method = "revpairwise", by = "timepoint_f")

  group_diff_df <- as.data.frame(group_diff, infer = c(TRUE, TRUE)) %>%
    normalise_ci() %>%
    mutate(
      tract = tr,
      timepoint_label = TP_SAFE_LABELS[as.character(timepoint_f)]
    )

  write_csv(
    group_diff_df,
    file.path(BASE, "tables", paste0("groupdiff_Control_minus_TBI_FD_", tr, "_fullpanel_MRupdate_no1158_agefix.csv"))
  )

  did <- contrast(
    group_diff,
    method = list(
      "DID_03-00" = c(-1,  1,  0),
      "DID_12-03" = c( 0, -1,  1),
      "DID_12-00" = c(-1,  0,  1)
    ),
    by = NULL
  )

  did_df <- as.data.frame(did, infer = c(TRUE, TRUE)) %>%
    normalise_ci() %>%
    mutate(tract = tr)

  write_csv(
    did_df,
    file.path(BASE, "tables", paste0("did_FD_", tr, "_fullpanel_MRupdate_no1158_agefix.csv"))
  )

  prob_df <- posterior_did_probs(fit, tr)
  all_prob[[tr]] <- prob_df

  write_csv(
    prob_df,
    file.path(BASE, "tables", paste0("did_posterior_prob_FD_", tr, "_fullpanel_MRupdate_no1158_agefix.csv"))
  )

  p <- ggplot(emm_df, aes(x = timepoint_f, y = emmean, color = group_f, group = group_f)) +
    geom_point(size = 3) +
    geom_line(linewidth = 1) +
    geom_errorbar(aes(ymin = lcl, ymax = ucl), width = 0.05) +
    labs(
      title = paste0(tr, " (full-panel whole-ROI) _Mean FD across all ROI fixels"),
      subtitle = "Whole-ROI measurements without effect-based masks; full panel",
      y = "FD mean",
      x = NULL,
      color = "Group"
    ) +
    scale_x_discrete(labels = TP_SAFE_LABELS) +
    theme_minimal(base_size = 13) +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold", size = 10),
      plot.subtitle = element_text(hjust = 0.5, size = 8),
      legend.position = "right",
      panel.grid.minor = element_blank()
    )

  ggsave(
    file.path(BASE, "plots", paste0("FD_", tr, "_fullpanel_MRupdate_no1158_agefix.png")),
    p, width = 7.5, height = 4, dpi = 300
  )

  comp <- did_df %>%
    left_join(prob_df, by = c("tract", "contrast")) %>%
    transmute(
      tract = tr,
      contrast,
      estimate,
      lower = lcl,
      upper = ucl,
      ci_excludes_zero = (lower > 0 | upper < 0),
      posterior_prob_gt0,
      posterior_prob_lt0,
      posterior_prob_direction
    )

  all_summ[[tr]] <- comp
}

master <- bind_rows(all_summ)
diagnostics_master <- bind_rows(all_diag)
prob_master <- bind_rows(all_prob)

if (nrow(diagnostics_master) > 0) {
  write_csv(
    diagnostics_master,
    file.path(BASE, "tables", "brms_model_diagnostics_FD_fullpanel_MRupdate_no1158_agefix.csv")
  )
}

if (nrow(prob_master) > 0) {
  write_csv(
    prob_master,
    file.path(BASE, "tables", "did_posterior_prob_summary_FD_fullpanel_MRupdate_no1158_agefix.csv")
  )
}

if (nrow(master) > 0) {
  write_csv(
    master,
    file.path(BASE, "tables", "group_time_interaction_summary_FD_fullpanel_MRupdate_no1158_agefix.csv")
  )

  cat("\n\u2705 Finished FD longitudinal modelling, FULL-PANEL SENSITIVITY ANALYSIS.\n")
  cat("Tables/plots/models saved under:\n", BASE, "\n")
  cat("Primary complete-case outputs under '", PRIMARY_BASE, "/models|tables|plots' were NOT modified.\n", sep = "")
} else {
  cat("\n\u26a0\ufe0f No tracts were fitted. See coverage_by_tract_FD_fullpanel_MRupdate_no1158_agefix.csv\n")
}


