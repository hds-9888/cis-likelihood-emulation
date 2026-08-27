#!/usr/bin/env Rscript
# discrepancy-budget sensitivity for wave-1 HM. one re-evaluation pass over the
# reproducible 50,000-point grid that stores the per-target implausibility components
# (|E[f]-val| and var[f]) so the F_REL / C0 sweep is pure arithmetic afterwards — no
# emulator is re-evaluated per setting. reuses the existing switched wave-1 emulators;
# builds/retrains nothing.
#
# implausibility (matches hmer::nth_implausible, validated to 8.9e-16 on a subset):
#   I_t(x) = |E_t(x) - val_t| / sqrt(var_t(x) + binom_se_t^2 + (F_REL*val_t)^2 + C0^2)
#   I_max(x) = max_t I_t(x)   (nth = 1);  NROY = { x : I_max(x) <= 3 }
# the design-adequacy gate is F_REL-independent (val <= max training output; no sigma),
# so the gated target set is fixed across the sweep (sim74 = 125, sim58/2 = 126).
#
# usage: Rscript hmw_disc_components.R SIM [N_grid=50000] [NCORES=8]
# outputs (results/version_switch/disc_sweep/, a new namespace — production untouched):
#   components_sim{S}.rds   list(NUM, VAR, num_truth, var_truth, val, binom_se, targets, ...)
#   disc_sweep_sim{S}.csv   one row per (F_REL, C0): NROY frac, truth I, retained, grid min, binder
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(hmer); library(lhs); library(parallel) })

if (!nzchar(Sys.getenv("RETICULATE_PYTHON"))) {
  cp <- Sys.getenv("CONDA_PREFIX")
  if (!nzchar(cp)) stop("FATAL: CONDA_PREFIX unset — activate cis_likelihood_emulation.")
  Sys.setenv(RETICULATE_PYTHON = file.path(cp, "bin", "python"))
}

args <- commandArgs(trailingOnly = TRUE)
SIM <- as.integer(args[1])
N_GRID <- if (length(args) >= 2) as.integer(args[2]) else 50000L
NCORES <- if (length(args) >= 3) as.integer(args[3]) else 8L
stopifnot(SIM %in% c(74L, 58L, 2L))
OUT <- "results/hmer_weekly"
ODIR <- "results/version_switch/disc_sweep"
dir.create(ODIR, showWarnings = FALSE, recursive = TRUE)
GRID_SEED <- 1000L + SIM
CUTOFF <- 3
cat(sprintf("=== disc components: sim=%d  n_grid=%d  ncores=%d  seed=%d ===\n",
            SIM, N_GRID, NCORES, GRID_SEED))

# gate (F_REL-independent) + targets
gt <- read.csv(sprintf("%s/gate_targets_sim%d.csv", OUT, SIM))
tg <- read.csv(sprintf("%s/targets_sim%d.csv", OUT, SIM))
keep <- gt$target[as.logical(gt$adequate)]
tg <- tg[match(keep, tg$target), ]
stopifnot(identical(tg$target, keep))
val <- tg$val; bse <- tg$binom_se; sig_prod <- tg$sigma_target
nT <- length(keep)
cat(sprintf("gated targets: %d/126 (dropped %d)\n", nT, 126L - nT))

# ranges + reproducible grid (identical to hmw_5)
em1 <- readRDS(sprintf("%s/ems_sim%d/em_%s.rds", OUT, SIM, keep[1]))
ranges <- em1$ranges; pnames <- names(ranges)
lo <- vapply(ranges, `[`, numeric(1), 1); hi <- vapply(ranges, `[`, numeric(1), 2)
set.seed(GRID_SEED); u <- randomLHS(N_GRID, 31L)
grid <- as.data.frame(sweep(sweep(u, 2, hi - lo, `*`), 2, lo, `+`)); colnames(grid) <- pnames
cat(sprintf("grid: %d x 31 over the emulator box\n", nrow(grid)))

# truth decode (reticulate; parent only, before any fork)
reticulate::py_run_string(sprintf('
import sys, json, warnings
warnings.filterwarnings("ignore")
for p in ("CIS-seir/sim_study_EoE_fixed", "CIS-seir"):
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, pandas as pd
from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS, N_DAYS, N_STRATA
_d = pd.read_csv("data/sim_output.csv", dtype={"age": "string"}, parse_dates=["date"], index_col=0)
_ds = _d[_d["sim"] == %d]
_lp = PROBABILISTIC_MODEL_CLASS(model, _ds["obs_positives"].to_numpy().reshape((N_DAYS, N_STRATA)),
        _ds["num_tests"].to_numpy().reshape((N_DAYS, N_STRATA)), PRIORS)
truth_names = list(_lp.get_param_names())
truth_vals = [float(x) for x in _lp.param_value_dict_to_array(json.load(open("data/sim_params.json"))[%d])]
', SIM, SIM))
truth_vals <- as.numeric(reticulate::py$truth_vals)
truth_names <- reticulate::py$truth_names
stopifnot(length(truth_vals) == 31L, identical(make.names(truth_names), pnames))
truth_df <- as.data.frame(setNames(as.list(truth_vals), pnames))
box_frac <- (truth_vals - lo) / (hi - lo)
truth_in_box <- all(box_frac >= 0 & box_frac <= 1)
cat(sprintf("truth: name/order guard OK; in_box=%s (%d/31 params outside)\n",
            truth_in_box, sum(box_frac < 0 | box_frac > 1)))

# per-target components on grid + truth (parallel, streaming)
t0 <- Sys.time()
comp <- mclapply(keep, function(t) {
  em <- readRDS(sprintf("%s/ems_sim%d/em_%s.rds", OUT, SIM, t))
  list(Eg = as.numeric(em$get_exp(grid)), Vg = as.numeric(em$get_cov(grid)),
       Et = as.numeric(em$get_exp(truth_df)), Vt = as.numeric(em$get_cov(truth_df)))
}, mc.cores = NCORES)
stopifnot(!any(vapply(comp, function(z) is.null(z$Eg) || inherits(z, "try-error"), logical(1))))
NUM <- vapply(seq_len(nT), function(j) comp[[j]]$Eg - val[j], numeric(N_GRID))   # N_grid x nT
VAR <- vapply(seq_len(nT), function(j) comp[[j]]$Vg,          numeric(N_GRID))
num_truth <- vapply(seq_len(nT), function(j) comp[[j]]$Et - val[j], numeric(1))
var_truth <- vapply(seq_len(nT), function(j) comp[[j]]$Vt,          numeric(1))
cat(sprintf("components computed in %.1f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))

saveRDS(list(sim = SIM, targets = keep, val = val, binom_se = bse, sigma_target = sig_prod,
             NUM = NUM, VAR = VAR, num_truth = num_truth, var_truth = var_truth,
             truth_in_box = truth_in_box, grid_seed = GRID_SEED, n_grid = N_GRID),
        sprintf("%s/components_sim%d.rds", ODIR, SIM))

# arithmetic sweep
imax_grid <- function(F, C0) {
  st2 <- bse^2 + (F * val)^2 + C0^2
  do.call(pmax, lapply(seq_len(nT), function(j) abs(NUM[, j]) / sqrt(VAR[, j] + st2[j])))
}
truth_per_target <- function(F, C0) {
  st2 <- bse^2 + (F * val)^2 + C0^2
  abs(num_truth) / sqrt(var_truth + st2)
}
settings <- list(c(0.05,0.002), c(0.075,0.002), c(0.10,0.002), c(0.15,0.002),
                 c(0.20,0.002), c(0.10,0.001))
rows <- lapply(settings, function(s) {
  F <- s[1]; C0 <- s[2]
  im <- imax_grid(F, C0); ti <- truth_per_target(F, C0)
  data.frame(sim = SIM, F_REL = F, C0_ABS = C0, n_targets = nT,
             n_nroy = sum(im <= CUTOFF), nroy_frac = mean(im <= CUTOFF),
             grid_min_imp = min(im), truth_imp = max(ti),
             truth_in_nroy = max(ti) <= CUTOFF, n_over_at_truth = sum(ti > CUTOFF),
             binder = keep[which.max(ti)], stringsAsFactors = FALSE)
})
sweep_df <- do.call(rbind, rows)
write.csv(sweep_df, sprintf("%s/disc_sweep_sim%d.csv", ODIR, SIM), row.names = FALSE)

# self-check: F_REL=0.10 must reproduce the stored hmw_5 NROY
sc <- sweep_df[sweep_df$F_REL == 0.10 & sweep_df$C0_ABS == 0.002, ]
cat(sprintf("\nSELF-CHECK sim%d @F_REL=0.10,C0=0.002: NROY=%d/%d (%.4f%%)  truth_I=%.4f  grid_min=%.4f\n",
            SIM, sc$n_nroy, N_GRID, 100 * sc$nroy_frac, sc$truth_imp, sc$grid_min_imp))
cat("  (compare to stored hmw_5: sim74 2.268%/2.787, sim58 36.218%/2.032, sim2 73.518%/1.539)\n\n")
print(sweep_df[, c("F_REL","C0_ABS","n_nroy","nroy_frac","grid_min_imp","truth_imp","truth_in_nroy","binder")], row.names = FALSE)
cat(sprintf("\nwrote %s/components_sim%d.rds + disc_sweep_sim%d.csv\n", ODIR, SIM, SIM))
