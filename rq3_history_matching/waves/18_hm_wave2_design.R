#!/usr/bin/env Rscript
# hmer wave-2 step A: generate a fresh space-filling design within the wave-1
# NROY using hmer's generate_new_design(). this avoids the bug of re-using the
# fixed grid (which produced duplicate parameter sets already in the wave-1
# training set, adding no new information).
#
# output: data/hmer_wave2_design_sim{S}.csv  (new parameter points in NROY)
#
# usage: Rscript hmer_6_wave2_design.R SIM_NUM [N_points]
.libPaths(c("~/R/library", .libPaths()))

suppressPackageStartupMessages({
    library(reticulate)
    library(hmer)
})

args <- commandArgs(trailingOnly = TRUE)
SIM_NUM <- if (length(args) >= 1) as.integer(args[1]) else 0
N_POINTS <- if (length(args) >= 2) as.integer(args[2]) else 2000L

LOG_EPSILON <- 1e-4
NOISE_FLOOR <- 1e-3
MODEL_SIGMA <- 0.75
WAVE_FROM <- 1  # generate within wave-1 NROY

cat("=== Wave-2 design generation ===\n")
cat("sim =", SIM_NUM, "  N_POINTS =", N_POINTS, "\n\n")

# load wave-1 emulators
ems <- readRDS(sprintf("results/hmer_phase1/emulators_wave%d_sim%d.rds", WAVE_FROM, SIM_NUM))
cat("Loaded", length(ems), "wave-1 emulators\n")

# rebuild targets (same recipe as wave 1)
np <- import("numpy")
prevalence <- np$load(sprintf("data/hmer_lhs_outputs_sim%d_prevalence.npy", SIM_NUM))
N_DAYS <- dim(prevalence)[2]; N_STRATA <- dim(prevalence)[3]
N_BINS <- 5; DAYS_PER_BIN <- ceiling(N_DAYS / N_BINS)
obs_data <- read.csv("data/sim_output.csv")
obs_sim <- obs_data[obs_data$sim == SIM_NUM, ]
obs_prevalence <- matrix(obs_sim$obs_prevalence, nrow = N_DAYS, ncol = N_STRATA, byrow = TRUE)
z_obs_orig <- numeric(N_BINS * N_STRATA); output_names <- character(N_BINS * N_STRATA)
k <- 1
for (b in 1:N_BINS) {
    ds <- (b-1)*DAYS_PER_BIN + 1; de <- min(b*DAYS_PER_BIN, N_DAYS)
    for (s in 1:N_STRATA) {
        z_obs_orig[k] <- mean(obs_prevalence[ds:de, s])
        output_names[k] <- sprintf("prev_b%d_s%d", b, s); k <- k + 1
    }
}
z_obs <- log(z_obs_orig + LOG_EPSILON)
obs_sigma <- pmax(0.10 * z_obs_orig, NOISE_FLOOR) / (z_obs_orig + LOG_EPSILON)
model_sigma <- rep(MODEL_SIGMA, length(z_obs))
target_var <- obs_sigma^2 + model_sigma^2
targets <- list()
for (j in seq_along(output_names)) {
    targets[[output_names[j]]] <- list(val = z_obs[j], sigma = sqrt(target_var[j]))
}

# generate fresh space-filling points within NROY
cat("\nGenerating", N_POINTS, "new design points within wave-1 NROY...\n")
set.seed(SIM_NUM + 7000)
t0 <- Sys.time()
new_design <- generate_new_design(ems, N_POINTS, targets, cutoff = 3, verbose = TRUE)
elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat("Generated", nrow(new_design), "points in", round(elapsed, 1), "s\n")

out_path <- sprintf("data/hmer_wave2_design_sim%d.csv", SIM_NUM)
write.csv(new_design, out_path, row.names = FALSE)
cat("Saved design to", out_path, "\n")
