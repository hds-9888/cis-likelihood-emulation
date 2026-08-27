#!/usr/bin/env Rscript
# hmer setup - step 7 (wave 2): retrain emulators on wave-0 LHS + wave-1 NROY
# + wave-2 NROY, then compute wave-2 NROY.
#
# variance budget: keep sigma_model = 0.75 (same as wave 1) so that any
# shrinkage in NROY is attributable to the emulator improving (smaller sigma_emu)
# rather than a tighter target. this is methodologically cleanest.
#
# usage:
#   Rscript hmer_7_wave2.R SIM_NUM
.libPaths(c("~/R/library", .libPaths()))

suppressPackageStartupMessages({
    library(reticulate)
    library(hmer)
    library(abind)
})

args <- commandArgs(trailingOnly = TRUE)
SIM_NUM <- if (length(args) >= 1) as.integer(args[1]) else 0
cat("Running hmer wave-2 for sim", SIM_NUM, "\n")

N_BINS <- 5
LOG_EPSILON <- 1e-4
NOISE_FLOOR <- 1e-3
MODEL_SIGMA_LOG <- 0.75   # same as wave 1; let sigma_emu drive shrinkage
N_GRID <- 50000
N_TRAIN_USE <- 3000       # slightly more than wave 1 (2500) given more "good" data

OUTPUT_DIR <- "results/hmer_phase1"
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

# 1. load all wave outputs and concatenate
np <- import("numpy")

load_outputs <- function(tag) {
    prev <- np$load(sprintf("data/hmer_%s_outputs_sim%d_prevalence.npy", tag, SIM_NUM))
    pars <- read.csv(sprintf("data/hmer_%s_outputs_sim%d_params.csv", tag, SIM_NUM))
    list(prev = prev, params = pars)
}

cat("Loading wave-0 LHS outputs...\n")
w0 <- load_outputs("lhs")
cat("  prev shape:", dim(w0$prev), "\n")

cat("Loading wave-1 outputs...\n")
w1 <- load_outputs("wave1")
cat("  prev shape:", dim(w1$prev), "\n")

cat("Loading wave-2 outputs...\n")
w2 <- load_outputs("wave2")
cat("  prev shape:", dim(w2$prev), "\n")

# concatenate
prev_combined <- abind(w0$prev, w1$prev, w2$prev, along = 1)
params_combined <- rbind(w0$params, w1$params, w2$params)
cat("Combined: prev shape:", dim(prev_combined),
    "  params shape:", dim(params_combined), "\n")

N_TRAIN_FULL <- dim(prev_combined)[1]
N_DAYS <- dim(prev_combined)[2]
N_STRATA <- dim(prev_combined)[3]
DAYS_PER_BIN <- ceiling(N_DAYS / N_BINS)

# aggregate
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
        output_names[k] <- sprintf("prev_b%d_s%d", b, s); k <- k + 1
    }
}
colnames(flat_outputs) <- output_names
flat_outputs <- log(flat_outputs + LOG_EPSILON)
cat("Log-output range:", round(range(flat_outputs), 3), "\n")

# 2. targets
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
        z_obs_orig[k] <- mean(obs_prevalence[ds:de, s]); k <- k + 1
    }
}
z_obs <- log(z_obs_orig + LOG_EPSILON)

obs_sigma_orig <- pmax(0.10 * z_obs_orig, NOISE_FLOOR)
obs_sigma <- obs_sigma_orig / (z_obs_orig + LOG_EPSILON)
model_sigma <- rep(MODEL_SIGMA_LOG, length(z_obs))
target_var <- obs_sigma^2 + model_sigma^2

targets <- list()
for (j in seq_along(output_names)) {
    targets[[output_names[j]]] <- list(val = z_obs[j], sigma = sqrt(target_var[j]))
}

# 3. train wave-2 emulators
param_ranges <- lapply(w0$params, function(x) c(min(x), max(x)))
train_df_full <- cbind(params_combined, as.data.frame(flat_outputs))

set.seed(SIM_NUM + 2000)
N_USE <- min(N_TRAIN_USE, nrow(train_df_full))
train_idx <- sample(seq_len(nrow(train_df_full)), N_USE)
train_df_sub <- train_df_full[train_idx, ]
cat("Using", N_USE, "of", nrow(train_df_full), "training points\n")

cat("\n=== Training wave-2 emulators ===\n")
t0 <- Sys.time()
ems_wave2 <- emulator_from_data(
    input_data = train_df_sub,
    output_names = output_names,
    ranges = param_ranges,
    order = 1,
    verbose = TRUE
)
elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat("Trained", length(ems_wave2), "emulators in", round(elapsed, 1), "s\n")

# 4. new NROY
cat("\n=== Computing wave-2 NROY ===\n")
set.seed(SIM_NUM)
grid <- sapply(param_ranges, function(r) runif(N_GRID, r[1], r[2]))
grid <- as.data.frame(grid)
colnames(grid) <- names(param_ranges)

t0 <- Sys.time()
imp <- nth_implausible(ems_wave2, grid, targets, n = 1)
elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat("Done in", round(elapsed, 1), "s\n")
cat("Distribution:\n"); print(summary(imp))

nroy_mask <- imp <= 3
cat("Wave-2 NROY size:", sum(nroy_mask), "/", N_GRID,
    sprintf("(%.2f%%)\n", 100 * sum(nroy_mask) / N_GRID))

# save
nroy_path <- sprintf("%s/nroy_wave2_sim%d.csv", OUTPUT_DIR, SIM_NUM)
write.csv(grid[nroy_mask, ], nroy_path, row.names = FALSE)
cat("Saved NROY to", nroy_path, "\n")

ems_path <- sprintf("%s/emulators_wave2_sim%d.rds", OUTPUT_DIR, SIM_NUM)
saveRDS(ems_wave2, ems_path)
cat("Saved emulators to", ems_path, "\n")

cat("\nDone with hmer wave-2 for sim", SIM_NUM, "\n")
