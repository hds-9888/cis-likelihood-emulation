#!/usr/bin/env Rscript
# Iskauskas protocol — CHECK 2: compute the two validation diagnostics hmw_4 does not
# emit per-point, directly from the held-out fold, for the methods section.
#
# for each of the 126 weekly emulators, over the ~8,000-row validation fold:
#   (iii) standardised error  U_i(x) = (f_sim(x) - E[f(x)]) / sqrt(var[f(x)])
#         [Iskauskas et al. 2024, JSS 109(10) §3.2 diagnostic (iii); their sign is
#          (f_sim - E), i.e. negative of hmer's get_diagnostic("se") num = E - f_sim.
#          |U| is identical; only the mean sign flips. disc_int = disc_ext = 0 here so
#          the denominator is sqrt(var[f]) alone.]
#   (ii)  emulator implausibility   I_em  = |z - E[f(x)]| / sqrt(var[f(x)] + sigma_t^2)
#         simulator implausibility   I_sim = |z - f_sim(x)| / sigma_t
#         [denominator of I_sim is sigma_target only — no emulator variance, no
#          discrepancy — exactly hmer get_diagnostic("ce")$sim. the 2x2 at cutoff 3 is
#          diagnostic (ii). Type I = emulator excludes what the simulator retains
#          (I_em>3 & I_sim<=3); Type II = emulator retains what the simulator excludes
#          (I_em<=3 & I_sim>3).]
#
# get_exp / get_cov are called once per emulator; U, I_em, I_sim are all derived from
# (E, var, f_sim, z, sigma_t) so the pointwise numbers are bit-identical to what hmer's
# three separate get_diagnostic() calls would return (same E, same var).
#
# streams ems_sim{S}/em_*.rds one at a time (~66 MB each); read-only; no Slurm.
# usage: Rscript _iskauskas_check2.R SIM
# writes:
#   results/version_switch/standardised_errors_sim{S}.csv   (per-point: target,val_row,U,i_em,i_sim)
#   results/version_switch/stderr_summary_sim{S}.csv        (per-target: U-dist + 2x2 counts)
#   results/version_switch/prior_box_ranges.csv             (once, on sim74: param,lo,hi)
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({library(hmer); library(reticulate)})

CUTOFF <- 3
OUT_DIR <- "results/version_switch"
if (!dir.exists(OUT_DIR)) dir.create(OUT_DIR, recursive = TRUE)

cp <- Sys.getenv("CONDA_PREFIX")
if (!nzchar(cp)) stop("CONDA_PREFIX unset — conda activate cis_likelihood_emulation first")
use_python(file.path(cp, "bin", "python"), required = TRUE)

args <- commandArgs(trailingOnly = TRUE)
SIM <- as.integer(args[1])
stopifnot(SIM %in% c(74L, 58L, 2L))
HM <- "results/hmer_weekly"

split <- readRDS(sprintf("%s/split_sim%d.rds", HM, SIM))
tg <- read.csv(sprintf("%s/targets_sim%d.csv", HM, SIM))
stopifnot(nrow(tg) == 126L, all(c("target","val","sigma_target") %in% names(tg)))
np <- import("numpy")
out <- np$load(sprintf("%s/wkprev_sim%d.npy", HM, SIM))
params <- read.csv(sprintf("%s/wkprev_sim%d_params.csv", HM, SIM))
stopifnot(nrow(out) == nrow(params), ncol(out) == 126L, ncol(params) == 31L)
colnames(out) <- tg$target
input_data <- cbind(params, as.data.frame(out))
val_df <- input_data[split$val_idx, ]
cat(sprintf("sim%d: %d validation rows, %d targets\n", SIM, nrow(val_df), nrow(tg)))

ems_dir <- sprintf("%s/ems_sim%d", HM, SIM)
pp_path <- sprintf("%s/standardised_errors_sim%d.csv", OUT_DIR, SIM)
sm_path <- sprintf("%s/stderr_summary_sim%d.csv", OUT_DIR, SIM)

pp_first <- TRUE
sm_rows <- vector("list", nrow(tg))
t0 <- Sys.time()
for (i in seq_len(nrow(tg))) {
  tname <- tg$target[i]; z <- tg$val[i]; s <- tg$sigma_target[i]
  em <- readRDS(file.path(ems_dir, sprintf("em_%s.rds", tname)))
  stopifnot(identical(em$output_name, tname))
  X <- val_df[, names(em$ranges)]
  E <- as.numeric(em$get_exp(X))
  V <- as.numeric(em$get_cov(X))          # pointwise var[f(x)]
  f <- val_df[[tname]]                     # held-out simulator output
  U <- (f - E) / sqrt(V)               # Iskauskas (iii), sign (sim - em)
  i_em <- abs(z - E) / sqrt(V + s^2)      # emulator implausibility (disc = 0)
  i_sim <- abs(z - f) / s                  # simulator implausibility (sigma_t only)

  # per-point rows (streamed, append)
  pp <- data.frame(target = tname, val_row = split$val_idx,
                   U = U, i_em = i_em, i_sim = i_sim)
  write.table(pp, pp_path, sep = ",", row.names = FALSE,
              col.names = pp_first, append = !pp_first, qmethod = "double")
  pp_first <- FALSE

  em_excl <- i_em  > CUTOFF               # emulator rules out (implausible)
  sim_excl <- i_sim > CUTOFF               # simulator rules out
  n <- length(U)
  sm_rows[[i]] <- data.frame(
    target = tname, n_val = n, sigma_target = s,
    # diagnostic (iii): standardised-error distribution
    U_mean = mean(U), U_sd = sd(U), U_abs_max = max(abs(U)),
    frac_absU_gt3 = mean(abs(U) > 3),      # over-confidence  (expected ~0.0027)
    frac_absU_lt1 = mean(abs(U) < 1),      # ~0.683 if N(0,1); ~1 => under-confidence/overfit
    # diagnostic (ii): emulator-vs-simulator 2x2 at cutoff 3
    n_typeI  = sum(em_excl & !sim_excl),   # emulator excludes, simulator retains  (the concern)
    n_typeII = sum(!em_excl & sim_excl),   # emulator retains,  simulator excludes
    n_both_excl = sum(em_excl & sim_excl),
    n_both_keep = sum(!em_excl & !sim_excl),
    frac_typeI  = mean(em_excl & !sim_excl),
    frac_typeII = mean(!em_excl & sim_excl),
    frac_misclass = mean(em_excl != sim_excl),
    stringsAsFactors = FALSE)
  if (i %% 20 == 0 || i == nrow(tg))
    cat(sprintf("  [%d/%d] %-14s |U|>3=%.4f  typeI=%d  (%.1f min)\n",
                i, nrow(tg), tname, mean(abs(U) > 3), sum(em_excl & !sim_excl),
                as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  rm(em, X, E, V, U, i_em, i_sim); if (i %% 25 == 0) gc(verbose = FALSE)
}
sm <- do.call(rbind, sm_rows)
write.csv(sm, sm_path, row.names = FALSE)
cat(sprintf("wrote %s (%d rows) and %s\n", sm_path, nrow(sm), pp_path))

# prior-box ranges (once) for CHECK 3 normalisation — identical across all 126 ems
if (SIM == 74L) {
  em1 <- readRDS(file.path(ems_dir, sprintf("em_%s.rds", tg$target[1])))
  rg <- em1$ranges
  rr <- data.frame(param = names(rg),
                    lo = vapply(rg, `[`, numeric(1), 1),
                    hi = vapply(rg, `[`, numeric(1), 2), row.names = NULL)
  write.csv(rr, sprintf("%s/prior_box_ranges.csv", OUT_DIR), row.names = FALSE)
  cat(sprintf("wrote %s/prior_box_ranges.csv (%d params)\n", OUT_DIR, nrow(rr)))
}

# quick console summary
cat(sprintf("\n--- CHECK 2 SUMMARY sim%d ---\n", SIM))
cat(sprintf("  |U|>3 frac  [min,median,max] = [%.4f, %.4f, %.4f]  (0.0027 expected)\n",
            min(sm$frac_absU_gt3), median(sm$frac_absU_gt3), max(sm$frac_absU_gt3)))
cat(sprintf("  |U|<1 frac  [min,median,max] = [%.3f, %.3f, %.3f]  (0.683 if N(0,1); ->1 = under-confident)\n",
            min(sm$frac_absU_lt1), median(sm$frac_absU_lt1), max(sm$frac_absU_lt1)))
cat(sprintf("  U sd        [min,median,max] = [%.3f, %.3f, %.3f]  (1 = calibrated; <1 = over-cautious)\n",
            min(sm$U_sd), median(sm$U_sd), max(sm$U_sd)))
cat(sprintf("  Type I  (em excl, sim keep) total = %d  per-target frac [median,max] = [%.4f, %.4f]\n",
            sum(sm$n_typeI), median(sm$frac_typeI), max(sm$frac_typeI)))
cat(sprintf("  Type II (em keep, sim excl) total = %d  per-target frac [median,max] = [%.4f, %.4f]\n",
            sum(sm$n_typeII), median(sm$frac_typeII), max(sm$frac_typeII)))
