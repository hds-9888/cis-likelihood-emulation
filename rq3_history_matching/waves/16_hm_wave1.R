#!/usr/bin/env Rscript
# hmer setup - step 5 (wave 1): retrain emulators on wave-0 LHS + wave-1 NROY,
# then compute new (tighter) NROY.
#
# workflow:
#   1. load wave-0 LHS outputs (5000 points, prior-box LHS)
#   2. load wave-1 NROY outputs (subset of wave-0 NROY parameters)
#   3. combine into augmented training set
#   4. subsample for tractable runtime
#   5. train new emulators with hmer (same setup as wave 0: log transform, order=1)
#   6. compute new NROY at 50k grid points using updated targets:
#        sigma_obs (real measurement noise, log-space)
#      + sigma_model = 0.5  (tighter than wave 0's 1.0, since emulator is more accurate)
#   7. save: new emulators + new NROY
#
# usage:
#   Rscript hmer_5_wave1.R SIM_NUM
.libPaths(c("~/R/library", .libPaths()))

suppressPackageStartupMessages({
    library(reticulate)
    library(hmer)
})

# parse arg
args <- commandArgs(trailingOnly = TRUE)
SIM_NUM <- if (length(args) >= 1) as.integer(args[1]) else 0
cat("Running hmer wave-1 for sim", SIM_NUM, "\n")

# constants
N_BINS <- 5
LOG_EPSILON <- 1e-4
NOISE_FLOOR <- 1e-3
MODEL_SIGMA_LOG <- 0.75   # tighter than wave 0 (was 1.0), but 0.5 ruled out Josh's posterior
N_GRID <- 50000
N_TRAIN_USE <- 2500       # subsample for tractable runtime (wave 0 used 2000)

OUTPUT_DIR <- "results/hmer_phase1"
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

# 1. load wave-0 and wave-1 outputs, aggregate
np <- import("numpy")

load_outputs <- function(tag) {
    prev_path <- sprintf("data/hmer_%s_outputs_sim%d_prevalence.npy", tag, SIM_NUM)
    params_path <- sprintf("data/hmer_%s_outputs_sim%d_params.csv", tag, SIM_NUM)
    prev <- np$load(prev_path)
    pars <- read.csv(params_path)
    list(prev = prev, params = pars)
}

cat("Loading wave-0 LHS outputs...\n")
w0 <- load_outputs("lhs")
cat("  prev shape:", dim(w0$prev), "\n")

cat("Loading wave-1 NROY outputs...\n")
w1 <- load_outputs("wave1")
cat("  prev shape:", dim(w1$prev), "\n")

# combine
prev_combined <- abind::abind(w0$prev, w1$prev, along = 1)
params_combined <- rbind(w0$params, w1$params)
cat("Combined: prev shape:", dim(prev_combined),
    "  params shape:", dim(params_combined), "\n")

N_TRAIN_FULL <- dim(prev_combined)[1]
N_DAYS <- dim(prev_combined)[2]
N_STRATA <- dim(prev_combined)[3]
DAYS_PER_BIN <- ceiling(N_DAYS / N_BINS)

# aggregate: mean prevalence per (bin, stratum)
agg_prev <- array(NA, dim = c(N_TRAIN_FULL, N_BINS, N_STRATA))
for (b in 1:N_BINS) {
    ds <- (b - 1) * DAYS_PER_BIN + 1
    de <- min(b * DAYS_PER_BIN, N_DAYS)
    agg_prev[, b, ] <- apply(prev_combined[, ds:de, , drop = FALSE], c(1, 3), mean)
}
flat_outputs <- matrix(agg_prev, nrow = N_TRAIN_FULL)
output_names <- character(N_BINS * N_STRATA)
k <- 1
for (b in 1:N_BINS) {
    for (s in 1:N_STRATA) {
        output_names[k] <- sprintf("prev_b%d_s%d", b, s)
        k <- k + 1
    }
}
colnames(flat_outputs) <- output_names

# log transform (same as wave 0)
flat_outputs <- log(flat_outputs + LOG_EPSILON)
cat("After log transform: range =", round(range(flat_outputs), 3), "\n")

# 2. load observations and aggregate (same recipe as wave 0)
obs_data <- read.csv("data/sim_output.csv")
obs_sim <- obs_data[obs_data$sim == SIM_NUM, ]
obs_prevalence <- matrix(obs_sim$obs_prevalence,
                         nrow = N_DAYS, ncol = N_STRATA, byrow = TRUE)
z_obs_orig <- numeric(N_BINS * N_STRATA)
k <- 1
for (b in 1:N_BINS) {
    ds <- (b - 1) * DAYS_PER_BIN + 1
    de <- min(b * DAYS_PER_BIN, N_DAYS)
    for (s in 1:N_STRATA) {
        z_obs_orig[k] <- mean(obs_prevalence[ds:de, s])
        k <- k + 1
    }
}
z_obs <- log(z_obs_orig + LOG_EPSILON)

# targets: sigma_obs same as wave 0, sigma_model tighter
obs_sigma_orig <- pmax(0.10 * z_obs_orig, NOISE_FLOOR)
obs_sigma <- obs_sigma_orig / (z_obs_orig + LOG_EPSILON)
model_sigma <- rep(MODEL_SIGMA_LOG, length(z_obs))
target_var <- obs_sigma^2 + model_sigma^2

targets <- list()
for (j in seq_along(output_names)) {
    targets[[output_names[j]]] <- list(val = z_obs[j], sigma = sqrt(target_var[j]))
}
cat("\nFirst target:", names(targets)[1],
    "-> val=", round(targets[[1]]$val, 3),
    "sigma=", round(targets[[1]]$sigma, 3), "\n")

# 3. build training data, subsample, train emulators
# parameter ranges from prior box (use wave-0 LHS params for range, which spans
# the original prior box; wave-1 NROY is a subset of that box).
param_ranges <- lapply(w0$params, function(x) c(min(x), max(x)))

train_df_full <- cbind(params_combined, as.data.frame(flat_outputs))

set.seed(SIM_NUM + 1000)  # different seed from wave 0
N_TRAIN_USE_FINAL <- min(N_TRAIN_USE, nrow(train_df_full))
train_idx <- sample(seq_len(nrow(train_df_full)), N_TRAIN_USE_FINAL)
train_df_sub <- train_df_full[train_idx, ]
cat("Using", N_TRAIN_USE_FINAL, "of", nrow(train_df_full), "training points\n")

cat("\n=== Training wave-1 emulators ===\n")
t0 <- Sys.time()
ems_wave1 <- emulator_from_data(
    input_data = train_df_sub,
    output_names = output_names,
    ranges = param_ranges,
    order = 1,
    verbose = TRUE
)
elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat("Trained", length(ems_wave1), "emulators in", round(elapsed, 1), "s\n")

# 4. compute new NROY
cat("\n=== Computing wave-1 NROY (sampling ~50k grid points) ===\n")
set.seed(SIM_NUM)
grid <- sapply(param_ranges, function(r) runif(N_GRID, r[1], r[2]))
grid <- as.data.frame(grid)
colnames(grid) <- names(param_ranges)

t0 <- Sys.time()
imp <- nth_implausible(ems_wave1, grid, targets, n = 1)
elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat("Implausibility computed in", round(elapsed, 1), "s\n")
cat("Distribution:\n"); print(summary(imp))

nroy_mask <- imp <= 3
cat("Wave-1 NROY size:", sum(nroy_mask), "/", N_GRID,
    sprintf("(%.2f%%)\n", 100 * sum(nroy_mask) / N_GRID))

# save
nroy_path <- sprintf("%s/nroy_wave1_sim%d.csv", OUTPUT_DIR, SIM_NUM)
write.csv(grid[nroy_mask, ], nroy_path, row.names = FALSE)
cat("Saved NROY to", nroy_path, "\n")

ems_path <- sprintf("%s/emulators_wave1_sim%d.rds", OUTPUT_DIR, SIM_NUM)
saveRDS(ems_wave1, ems_path)
cat("Saved emulators to", ems_path, "\n")

cat("\nDone with hmer wave-1 for sim", SIM_NUM, "\n")
