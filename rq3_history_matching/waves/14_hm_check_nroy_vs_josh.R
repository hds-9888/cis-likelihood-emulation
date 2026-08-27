#!/usr/bin/env Rscript
# diagnostic: does the wave-0 NROY contain Josh's posterior?
# for each sim that has wave-0 results, compute the implausibility at Josh's
# posterior samples and report what fraction land inside NROY (I <= 3).
.libPaths(c("~/R/library", .libPaths()))

suppressPackageStartupMessages({
    library(hmer)
    library(reticulate)
})

args <- commandArgs(trailingOnly = TRUE)
SIM_NUM <- if (length(args) >= 1) as.integer(args[1]) else 0
LOG_EPSILON <- 1e-4

cat("=== Checking sim", SIM_NUM, "===\n\n")

# 1. load NROY and emulators
nroy <- read.csv(sprintf("results/hmer_phase1/nroy_wave0_sim%d.csv", SIM_NUM))
ems <- readRDS(sprintf("results/hmer_phase1/emulators_wave0_sim%d.rds", SIM_NUM))
cat("NROY size:", nrow(nroy), "\n")
cat("Emulators:", length(ems), "\n\n")

param_names <- colnames(nroy)

# 2. load Josh's posterior samples for this sim (local cached copy)
josh_path <- sprintf("results/phase3_history_matching/true_lmax_sim%d_josh.csv", SIM_NUM)
josh_wide <- read.csv(josh_path)
# keep only the 31 parameter columns, in the same order as NROY
josh_wide <- josh_wide[, param_names]
cat("Josh's samples:", nrow(josh_wide), "rows x", ncol(josh_wide), "cols\n")

# thin Josh's samples to ~1000 for faster implausibility eval
set.seed(1)
josh_thin <- josh_wide[sample(nrow(josh_wide), min(1000, nrow(josh_wide))), ]
cat("Thinned to:", nrow(josh_thin), "samples\n\n")

# 3. reconstruct the targets used at wave-0 (same recipe as the R script)
np <- import("numpy")
prevalence <- np$load(sprintf("data/hmer_lhs_outputs_sim%d_prevalence.npy", SIM_NUM))
N_DAYS <- dim(prevalence)[2]
N_STRATA <- dim(prevalence)[3]
N_BINS <- 5
DAYS_PER_BIN <- ceiling(N_DAYS / N_BINS)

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
        output_names[k] <- sprintf("prev_b%d_s%d", b, s)
        k <- k + 1
    }
}
z_obs <- log(z_obs_orig + LOG_EPSILON)
NOISE_FLOOR <- 1e-3
obs_sigma_orig <- pmax(0.10 * z_obs_orig, NOISE_FLOOR)
obs_sigma <- obs_sigma_orig / (z_obs_orig + LOG_EPSILON)
model_sigma <- rep(1.0, length(z_obs))
target_var <- obs_sigma^2 + model_sigma^2

targets <- list()
for (j in seq_along(output_names)) {
    targets[[output_names[j]]] <- list(val = z_obs[j], sigma = sqrt(target_var[j]))
}

# 4. compute implausibility at Josh's posterior samples
cat("=== Implausibility at Josh's posterior samples ===\n")
josh_imp <- nth_implausible(ems, josh_thin, targets, n = 1)
cat("Distribution:\n")
print(summary(josh_imp))
in_nroy <- mean(josh_imp <= 3)
cat(sprintf("\n# Josh samples in NROY (I <= 3): %d / %d (%.1f%%)\n",
    sum(josh_imp <= 3), length(josh_imp), 100 * in_nroy))

# 5. for context: implausibility at NROY points themselves (sanity check)
nroy_imp <- nth_implausible(ems, nroy[1:min(1000, nrow(nroy)), ], targets, n = 1)
cat(sprintf("\nFor reference: implausibility at NROY points (sample of %d):\n",
    length(nroy_imp)))
print(summary(nroy_imp))

# 6. Per-parameter range comparison: Josh's 95% CI vs NROY bounding box
cat("\n=== Per-parameter ranges (Josh 95%% CI vs NROY box) ===\n")
for (p in param_names) {
    josh_lo <- quantile(josh_wide[, p], 0.025)
    josh_hi <- quantile(josh_wide[, p], 0.975)
    nroy_lo <- min(nroy[, p])
    nroy_hi <- max(nroy[, p])
    contains <- josh_lo >= nroy_lo && josh_hi <= nroy_hi
    marker <- if (contains) " " else "*"
    cat(sprintf(" %s %-18s  Josh: [%8.3f, %8.3f]  NROY: [%8.3f, %8.3f]\n",
        marker, p, josh_lo, josh_hi, nroy_lo, nroy_hi))
}
cat("\n  * = Josh's 95%% CI extends outside NROY bounding box\n")
