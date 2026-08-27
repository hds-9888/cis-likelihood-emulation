#!/usr/bin/env Rscript
# reload an existing wave-N emulator set and recompute NROY with a different
# sigma_model. lets us re-tune the variance budget without retraining the
# emulators (~50 min retrain vs ~40 min NROY-only).
#
# usage:
#   Rscript hmer_5b_recompute_nroy.R SIM_NUM WAVE SIGMA_model [N_grid]
.libPaths(c("~/R/library", .libPaths()))

suppressPackageStartupMessages({
    library(reticulate)
    library(hmer)
})

args <- commandArgs(trailingOnly = TRUE)
SIM_NUM <- if (length(args) >= 1) as.integer(args[1]) else 0
WAVE <- if (length(args) >= 2) as.integer(args[2]) else 1
SIGMA_MODEL <- if (length(args) >= 3) as.numeric(args[3]) else 0.75
N_GRID <- if (length(args) >= 4) as.integer(args[4]) else 50000L

cat("=== Recompute NROY ===\n")
cat("sim =", SIM_NUM, "  wave =", WAVE, "  sigma_model =", SIGMA_MODEL,
    "  N_GRID =", N_GRID, "\n\n")

LOG_EPSILON <- 1e-4
NOISE_FLOOR <- 1e-3
OUTPUT_DIR <- "results/hmer_phase1"

# load existing emulators
ems_path <- sprintf("%s/emulators_wave%d_sim%d.rds", OUTPUT_DIR, WAVE, SIM_NUM)
cat("Loading", ems_path, "\n")
ems <- readRDS(ems_path)
cat("  ", length(ems), "emulators\n")

# param ranges from the emulator object
param_ranges <- ems[[1]]$ranges

# rebuild targets (same aggregation as training scripts)
np <- import("numpy")
prevalence <- np$load(sprintf("data/hmer_lhs_outputs_sim%d_prevalence.npy", SIM_NUM))
N_DAYS <- dim(prevalence)[2]; N_STRATA <- dim(prevalence)[3]
N_BINS <- 5; DAYS_PER_BIN <- ceiling(N_DAYS / N_BINS)
obs_data <- read.csv("data/sim_output.csv")
obs_sim <- obs_data[obs_data$sim == SIM_NUM, ]
obs_prevalence <- matrix(obs_sim$obs_prevalence, nrow = N_DAYS, ncol = N_STRATA, byrow = TRUE)
z_obs_orig <- numeric(N_BINS * N_STRATA)
output_names <- character(N_BINS * N_STRATA)
k <- 1
for (b in 1:N_BINS) {
    ds <- (b-1)*DAYS_PER_BIN + 1; de <- min(b*DAYS_PER_BIN, N_DAYS)
    for (s in 1:N_STRATA) {
        z_obs_orig[k] <- mean(obs_prevalence[ds:de, s])
        output_names[k] <- sprintf("prev_b%d_s%d", b, s); k <- k + 1
    }
}
z_obs <- log(z_obs_orig + LOG_EPSILON)
obs_sigma_orig <- pmax(0.10 * z_obs_orig, NOISE_FLOOR)
obs_sigma <- obs_sigma_orig / (z_obs_orig + LOG_EPSILON)
model_sigma <- rep(SIGMA_MODEL, length(z_obs))
target_var <- obs_sigma^2 + model_sigma^2

targets <- list()
for (j in seq_along(output_names)) {
    targets[[output_names[j]]] <- list(val = z_obs[j], sigma = sqrt(target_var[j]))
}
cat("First target sigma:", round(targets[[1]]$sigma, 3), "\n\n")

# grid + implausibility
set.seed(SIM_NUM)
grid <- sapply(param_ranges, function(r) runif(N_GRID, r[1], r[2]))
grid <- as.data.frame(grid)
colnames(grid) <- names(param_ranges)

cat("Computing implausibility at", N_GRID, "grid points...\n")
t0 <- Sys.time()
imp <- nth_implausible(ems, grid, targets, n = 1)
elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat("Done in", round(elapsed, 1), "s\n")
cat("Distribution:\n"); print(summary(imp))

nroy_mask <- imp <= 3
nroy_size <- sum(nroy_mask)
cat(sprintf("\nNROY size: %d / %d (%.2f%%)\n",
    nroy_size, N_GRID, 100 * nroy_size / N_GRID))

# save
nroy_path <- sprintf("%s/nroy_wave%d_sim%d.csv", OUTPUT_DIR, WAVE, SIM_NUM)
write.csv(grid[nroy_mask, ], nroy_path, row.names = FALSE)
cat("Saved to", nroy_path, "\n")
