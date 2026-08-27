#!/usr/bin/env Rscript
# hmer setup - step 2: wave-0 emulator training and NROY computation
#
# workflow:
#   1. load LHS parameters (5000 x 31) and simulator outputs
#      (incidence + prevalence at 147 days x 6 strata)
#   2. aggregate prevalence to monthly-by-stratum (5 months x 6 strata = 30 outputs)
#   3. aggregate observed prevalence (z) the same way
#   4. train hmer Bayes linear emulators on the 30 outputs
#   5. compute NROY using implausibility I^2(theta) <= 9
#   6. save NROY parameter samples for wave-1
#
# usage:
#   Rscript hmer_2_wave0.R SIM_NUM
.libPaths(c("~/R/library", .libPaths()))

suppressPackageStartupMessages({
    library(reticulate)
    library(hmer)
    library(dplyr)
    library(tidyr)
})

# parse arg
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
    SIM_NUM <- 99
    cat("Defaulting to SIM_NUM=99\n")
} else {
    SIM_NUM <- as.integer(args[1])
}
cat("Running hmer wave-0 for sim", SIM_NUM, "\n")

# output directory
OUTPUT_DIR <- "results/hmer_phase1"
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

# 1. load simulator outputs (via reticulate to read .npy files)
np <- import("numpy")

inc_path <- sprintf("data/hmer_lhs_outputs_sim%d_incidence.npy", SIM_NUM)
prev_path <- sprintf("data/hmer_lhs_outputs_sim%d_prevalence.npy", SIM_NUM)
theta_path <- sprintf("data/hmer_lhs_outputs_sim%d_theta.npy", SIM_NUM)
params_path <- sprintf("data/hmer_lhs_outputs_sim%d_params.csv", SIM_NUM)

cat("Loading simulator outputs from", inc_path, "...\n")
incidence <- np$load(inc_path)       # (5000, 147, 6)
prevalence <- np$load(prev_path)     # (5000, 147, 6)
theta_test <- np$load(theta_path)    # (5000,)
params <- read.csv(params_path)

cat("Incidence shape:", dim(incidence), "\n")
cat("Prevalence shape:", dim(prevalence), "\n")
cat("Params shape:", dim(params), "\n")

N_TRAIN <- dim(prevalence)[1]   # 5000
N_DAYS <- dim(prevalence)[2]    # 147
N_STRATA <- dim(prevalence)[3]  # 6

# 2. aggregate prevalence to monthly-by-stratum
# dates: 2020-08-31 to 2021-01-24 (147 days, ~5 months)
# group days into 5 ~equal bins
DAYS_PER_BIN <- ceiling(N_DAYS / 5)  # ~30 days
N_BINS <- 5
cat("Aggregating", N_DAYS, "days into", N_BINS, "bins of ~", DAYS_PER_BIN, "days\n")

# compute bin means: shape (5000, 5, 6) = (LHS points, time bins, strata)
agg_prev <- array(NA, dim = c(N_TRAIN, N_BINS, N_STRATA))
for (b in 1:N_BINS) {
    day_start <- (b - 1) * DAYS_PER_BIN + 1
    day_end <- min(b * DAYS_PER_BIN, N_DAYS)
    # mean over days within bin
    agg_prev[, b, ] <- apply(prevalence[, day_start:day_end, , drop = FALSE],
                              c(1, 3), mean)
}

# flatten to (5000, 30) data frame; columns named bin1_strat1, ...
flat_outputs <- matrix(agg_prev, nrow = N_TRAIN)
output_names <- character(N_BINS * N_STRATA)
k <- 1
for (b in 1:N_BINS) {
    for (s in 1:N_STRATA) {
        output_names[k] <- sprintf("prev_b%d_s%d", b, s)
        k <- k + 1
    }
}
colnames(flat_outputs) <- output_names

cat("Aggregated output matrix:", dim(flat_outputs), "\n")
cat("First few output names:", head(output_names), "\n")

# log-transform outputs: most LHS points produce near-zero prevalence, which
# pulls a linear emulator toward predicting ~0 everywhere. log(prev + eps)
# spreads the distribution out so linear regression has signal to work with.
LOG_EPSILON <- 1e-4
flat_outputs <- log(flat_outputs + LOG_EPSILON)
cat("After log transform: range =", round(range(flat_outputs), 3),
    "  median =", round(median(flat_outputs), 3), "\n")

# 3. load observed data and aggregate same way
cat("\nLoading observed data for sim", SIM_NUM, "...\n")
obs_data <- read.csv("data/sim_output.csv")
obs_sim <- obs_data[obs_data$sim == SIM_NUM, ]
# reshape: 147 days x 6 strata
obs_prevalence <- matrix(obs_sim$obs_prevalence, nrow = N_DAYS, ncol = N_STRATA, byrow = TRUE)
num_tests <- matrix(obs_sim$num_tests, nrow = N_DAYS, ncol = N_STRATA, byrow = TRUE)
obs_positives <- matrix(obs_sim$obs_positives, nrow = N_DAYS, ncol = N_STRATA, byrow = TRUE)

# same aggregation: mean obs prevalence per bin per stratum
z_obs <- numeric(N_BINS * N_STRATA)
k <- 1
for (b in 1:N_BINS) {
    day_start <- (b - 1) * DAYS_PER_BIN + 1
    day_end <- min(b * DAYS_PER_BIN, N_DAYS)
    for (s in 1:N_STRATA) {
        z_obs[k] <- mean(obs_prevalence[day_start:day_end, s])
        k <- k + 1
    }
}

cat("z_obs (first 6):", round(z_obs[1:6], 5), "\n")
cat("z_obs range:", round(range(z_obs), 5), "\n")

# log-transform z_obs to match training-output space.
# sigma transforms via delta method: d log(y+eps)/dy = 1/(y+eps),
# so sigma_log = sigma_original / (z_obs + eps).
z_obs_orig <- z_obs
z_obs <- log(z_obs + LOG_EPSILON)
cat("After log transform, z_obs (first 6):", round(z_obs[1:6], 3), "\n")
cat("z_obs range:", round(range(z_obs), 3), "\n")

# 4. set up hmer training data
# parameter ranges (used by hmer internally)
param_ranges <- lapply(params, function(x) c(min(x), max(x)))
names(param_ranges) <- colnames(params)

# combine params + outputs into single data frame for hmer
train_df <- cbind(params, as.data.frame(flat_outputs))

# targets: observed values + variances (in log space).
# observation noise: 10% relative + small absolute floor (real measurement noise).
# model discrepancy: large at wave 0 to acknowledge emulator inadequacy
# (standard hmer practice — later waves can tighten this as the emulator improves).
NOISE_FLOOR <- 1e-3
obs_sigma_orig <- pmax(0.10 * z_obs_orig, NOISE_FLOOR)
# delta-method transform obs noise to log scale
obs_sigma <- obs_sigma_orig / (z_obs_orig + LOG_EPSILON)
# model discrepancy in log space: allow factor-of-e ~ 2.7x slack per output
model_sigma <- rep(1.0, length(z_obs))
target_var <- obs_sigma^2 + model_sigma^2

targets <- list()
for (j in seq_along(output_names)) {
    targets[[output_names[j]]] <- list(
        val = z_obs[j],
        sigma = sqrt(target_var[j])
    )
}

cat("\nFirst target:", names(targets)[1], "->",
    "val=", round(targets[[1]]$val, 5),
    "sigma=", round(targets[[1]]$sigma, 5), "\n")

# 5. train hmer emulators (Bayes linear)
cat("\n=== Training hmer emulators ===\n")
t0 <- Sys.time()

# subsample training points for tractable runtime.
# 5000 points x 31 params x 30 outputs would take ~15h; 2000 points is much
# faster (~1h) with minimal accuracy cost given the regression-surface step.
N_TRAIN_USE <- min(2000, nrow(train_df))
set.seed(SIM_NUM)
train_idx <- sample(seq_len(nrow(train_df)), N_TRAIN_USE)
train_df_sub <- train_df[train_idx, ]
cat("Using", N_TRAIN_USE, "of", nrow(train_df), "training points\n")

ems_wave0 <- emulator_from_data(
    input_data = train_df_sub,
    output_names = output_names,
    ranges = param_ranges,
    order = 1,            # linear regression surface only (no quadratic/cubic)
    verbose = TRUE
)

elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat("Trained", length(ems_wave0), "emulators in", round(elapsed, 1), "s\n")

# 6. compute implausibility and NROY
cat("\n=== Computing NROY (sampling ~50k grid points) ===\n")

# generate ~50k random samples in parameter space
N_GRID <- 50000
set.seed(SIM_NUM)
grid <- sapply(param_ranges, function(r) runif(N_GRID, r[1], r[2]))
grid <- as.data.frame(grid)
colnames(grid) <- names(param_ranges)

cat("Evaluating implausibility at", N_GRID, "points...\n")
imp_results <- nth_implausible(ems_wave0, grid, targets, n = 1)

# NROY = points with implausibility <= 3 (the standard 3σ threshold per output)
nroy_mask <- imp_results <= 3
nroy_points <- grid[nroy_mask, ]
cat("NROY size:", nrow(nroy_points), "/", N_GRID,
    sprintf("(%.2f%%)", 100 * nrow(nroy_points) / N_GRID), "\n")

# save results
nroy_path <- sprintf("%s/nroy_wave0_sim%d.csv", OUTPUT_DIR, SIM_NUM)
write.csv(nroy_points, nroy_path, row.names = FALSE)
cat("Saved NROY points to", nroy_path, "\n")

emulators_path <- sprintf("%s/emulators_wave0_sim%d.rds", OUTPUT_DIR, SIM_NUM)
saveRDS(ems_wave0, emulators_path)
cat("Saved emulators to", emulators_path, "\n")

cat("\nDone with hmer wave-0 for sim", SIM_NUM, "\n")
