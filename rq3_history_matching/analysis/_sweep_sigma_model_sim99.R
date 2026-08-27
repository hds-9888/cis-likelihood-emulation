#!/usr/bin/env Rscript
# σ_model sweep for sim-99 wave-0 NROY — reuses the existing
# emulators_wave0_sim99.rds (no retraining, no emulator_from_data call).
#
# for σ_model ∈ {1.0, 0.75, 0.5, 0.3, 0.2}, report:
#   - NROY % of the 50,000-point prior-box grid
#   - retention % of Josh's 1,000-sample posterior
#   - implausibility distribution at Josh's draws
#
# single emulator-prediction pass: get_exp + get_cov for each of the 30
# emulators on the grid and Josh's draws. σ_model only enters via the
# target-variance denominator, so the sweep is pure arithmetic on the cache.
#
# writes per-σ_model NROY CSVs to results/hmer_phase1/nroy_wave0_sim99_sigma{X}.csv
# (the σ_model=1.0 file is not overwritten — 13.R already wrote that one).
.libPaths(c("~/R/library", .libPaths()))

suppressPackageStartupMessages({
    library(hmer)
    library(reticulate)
})

SIM_NUM <- 99L
LOG_EPSILON <- 1e-4
NOISE_FLOOR <- 1e-3
N_GRID <- 50000L
SIGMA_VALUES <- c(1.0, 0.75, 0.5, 0.3, 0.2)
OUTPUT_DIR <- "results/hmer_phase1"
EMS_PATH <- sprintf("%s/emulators_wave0_sim%d.rds", OUTPUT_DIR, SIM_NUM)
JOSH_PATH <- sprintf("results/phase3_history_matching/true_lmax_sim%d_josh.csv", SIM_NUM)
N_JOSH <- 1000L

cat("=== σ_model sweep for sim", SIM_NUM, "wave-0 NROY ===\n")
cat("  emulators:", EMS_PATH, "\n")
cat("  σ_model values:", SIGMA_VALUES, "\n\n")

# ── 1. load emulators (no retraining) ──
t0 <- Sys.time()
cat("Loading emulators...\n")
ems <- readRDS(EMS_PATH)
cat("  loaded", length(ems), "emulators in",
    round(as.numeric(difftime(Sys.time(), t0, units="secs")), 1), "s\n")

param_ranges <- ems[[1]]$ranges
param_names <- names(param_ranges)
N_EM <- length(ems)
output_names_in_ems <- vapply(ems, function(e) e$output_name, character(1))
cat("  param ranges from emulator object (", length(param_ranges), "params)\n")
cat("  output names: first 3:", head(output_names_in_ems, 3), "\n")

# ── 2. rebuild grid (same set.seed + ranges as 13.R / 17.R) ──
set.seed(SIM_NUM)
grid <- as.data.frame(sapply(param_ranges, function(r) runif(N_GRID, r[1], r[2])))
colnames(grid) <- param_names
cat("  grid:", nrow(grid), "x", ncol(grid), "\n\n")

# ── 3. rebuild z_obs and σ_obs (same aggregation as 13.R) ──
np <- import("numpy")
prevalence <- np$load(sprintf("data/hmer_lhs_outputs_sim%d_prevalence.npy", SIM_NUM))
N_DAYS <- dim(prevalence)[2]
N_STRATA <- dim(prevalence)[3]
N_BINS <- 5L
DAYS_PER_BIN <- ceiling(N_DAYS / N_BINS)

obs_data <- read.csv("data/sim_output.csv")
obs_sim <- obs_data[obs_data$sim == SIM_NUM, ]
obs_prev <- matrix(obs_sim$obs_prevalence, nrow=N_DAYS, ncol=N_STRATA, byrow=TRUE)
z_obs_orig <- numeric(N_BINS * N_STRATA)
out_names <- character(N_BINS * N_STRATA)
k <- 1
for (b in 1:N_BINS) {
    ds <- (b-1)*DAYS_PER_BIN + 1; de <- min(b*DAYS_PER_BIN, N_DAYS)
    for (s in 1:N_STRATA) {
        z_obs_orig[k] <- mean(obs_prev[ds:de, s])
        out_names[k] <- sprintf("prev_b%d_s%d", b, s)
        k <- k + 1
    }
}
z_obs <- log(z_obs_orig + LOG_EPSILON)
obs_sigma_orig <- pmax(0.10 * z_obs_orig, NOISE_FLOOR)
obs_sigma <- obs_sigma_orig / (z_obs_orig + LOG_EPSILON)   # length 30

# ── reorder z_obs and obs_sigma to match the emulator output ordering exactly ──
ord <- match(output_names_in_ems, out_names)
stopifnot(!any(is.na(ord)))
z_obs <- z_obs[ord]
obs_sigma <- obs_sigma[ord]
cat("  built", N_BINS, "bins x", N_STRATA, "strata =", length(z_obs),
    "targets; matched ordering to emulators\n\n")

# ── 4. load Josh's posterior draws + thin to 1000 ──
cat("Loading Josh's sim-99 posterior...\n")
josh_full <- read.csv(JOSH_PATH)
josh <- josh_full[, param_names]   # 31 param cols only
set.seed(1)
josh <- josh[sample(nrow(josh_full), min(N_JOSH, nrow(josh_full))), ]
cat("  thinned to", nrow(josh), "draws\n\n")

# ── 5. predict from each emulator once on grid and on Josh ──
cat("Predicting from", N_EM, "emulators on grid and Josh draws (one pass)...\n")
t_pred <- Sys.time()
exp_grid <- matrix(NA_real_, nrow=N_GRID,        ncol=N_EM)
var_grid <- matrix(NA_real_, nrow=N_GRID,        ncol=N_EM)
exp_josh <- matrix(NA_real_, nrow=nrow(josh),    ncol=N_EM)
var_josh <- matrix(NA_real_, nrow=nrow(josh),    ncol=N_EM)
for (j in seq_len(N_EM)) {
    t_em <- Sys.time()
    exp_grid[, j] <- ems[[j]]$get_exp(grid)
    var_grid[, j] <- ems[[j]]$get_cov(grid)
    exp_josh[, j] <- ems[[j]]$get_exp(josh)
    var_josh[, j] <- ems[[j]]$get_cov(josh)
    elap <- round(as.numeric(difftime(Sys.time(), t_em, units="secs")), 1)
    cat(sprintf("  [%2d/%d] %s done in %.1fs\n", j, N_EM,
                output_names_in_ems[j], elap))
}
cat(sprintf("Total prediction time: %.1f s\n\n",
            as.numeric(difftime(Sys.time(), t_pred, units="secs"))))

# ── 6. sweep σ_model ──
cat("=== Sweeping σ_model ===\n\n")
fmt <- function(x, k=3) formatC(x, format="f", digits=k)

# build the result table
results <- list()
cat(sprintf("%-7s  %-13s  %-15s  %-10s  %s\n",
            "σ_model", "NROY % of box", "Josh retained %", "max grid I",
            "Josh I (median / mean / max)"))
cat(strrep("-", 90), "\n", sep="")

for (sigma_model in SIGMA_VALUES) {
    target_var <- obs_sigma^2 + sigma_model^2   # length 30 (per output)
    # broadcast to per-(point, output)
    tv_grid <- matrix(rep(target_var, each=N_GRID),     nrow=N_GRID, byrow=FALSE)
    tv_josh <- matrix(rep(target_var, each=nrow(josh)), nrow=nrow(josh), byrow=FALSE)
    z_grid <- matrix(rep(z_obs,      each=N_GRID),     nrow=N_GRID, byrow=FALSE)
    z_josh <- matrix(rep(z_obs,      each=nrow(josh)), nrow=nrow(josh), byrow=FALSE)

    # I_j(θ) = |E[f_j] - z_j| / sqrt(σ_emu_j^2 + σ_model^2 + σ_obs_j^2)
    I_grid_per_out <- abs(exp_grid - z_grid) / sqrt(var_grid + tv_grid)
    I_josh_per_out <- abs(exp_josh - z_josh) / sqrt(var_josh + tv_josh)
    I_max_grid <- apply(I_grid_per_out, 1, max)
    I_max_josh <- apply(I_josh_per_out, 1, max)

    nroy_frac <- mean(I_max_grid <= 3)
    josh_frac <- mean(I_max_josh <= 3)
    max_grid <- max(I_max_grid)
    med_josh <- median(I_max_josh)
    mean_josh <- mean(I_max_josh)
    max_josh <- max(I_max_josh)

    cat(sprintf("%-7.2f  %-13.2f  %-15.2f  %-10.2f  %.2f / %.2f / %.2f\n",
                sigma_model, 100*nroy_frac, 100*josh_frac, max_grid,
                med_josh, mean_josh, max_josh))

    # save NROY CSV for this σ_model (never overwrite the σ=1.0 file)
    if (sigma_model != 1.0) {
        out_path <- sprintf("%s/nroy_wave0_sim%d_sigma%.2f.csv",
                            OUTPUT_DIR, SIM_NUM, sigma_model)
        write.csv(grid[I_max_grid <= 3, ], out_path, row.names=FALSE)
        # (silent here; reported at end)
    }

    results[[length(results) + 1]] <- list(
        sigma_model=sigma_model,
        nroy_frac=nroy_frac, josh_frac=josh_frac,
        max_grid_I=max_grid, josh_I_med=med_josh,
        josh_I_mean=mean_josh, josh_I_max=max_josh)
}

cat("\nNROY CSVs written (excluding the σ_model=1.0 baseline which 13.R already produced):\n")
for (sigma_model in SIGMA_VALUES) {
    if (sigma_model == 1.0) next
    out_path <- sprintf("%s/nroy_wave0_sim%d_sigma%.2f.csv",
                        OUTPUT_DIR, SIM_NUM, sigma_model)
    info <- file.info(out_path)
    cat(sprintf("  %s  (%d bytes)\n", out_path,
                if (is.na(info$size)) NA_integer_ else as.integer(info$size)))
}

cat("\nDone.\n")
