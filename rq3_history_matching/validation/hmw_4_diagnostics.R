#!/usr/bin/env Rscript
# layer-1 HM, step 4: HELD-OUT validation DIAGNOSTICS for the 126 weekly emulators.
#
# hmw_3 built the emulators on TRAIN_N=2000 of the 10,000-row pool and saved the
# validation indices (~8,000 rows) to split_sim{S}.rds without scoring them — so the
# only fit statistic that exists so far is the training regression-surface adj_r2 in
# emdiag_sim{S}.csv. this script scores the held-out fold, which is the first
# out-of-sample evidence that these emulators are fit to gate an NROY.
#
# diagnostics are hmer's own: get_diagnostic(em, targets, validation, which_diag=...)
# for "se" (standardised error), "cd" (comparison / 3-sigma credible interval) and
# "ce" (classification error vs the implausibility cutoff). get_diagnostic is the
# per-emulator engine that validation_diagnostics() wraps; we call it directly because
# validation_diagnostics() is a plotting wrapper (it opens par()/hist() devices and
# returns only the failing points), which is wrong for a headless 126-target sweep.
# formulae are hmer's, not reimplemented:
#   se: error = (E[f(x)] - z_obs) / sqrt(var[f(x)] + disc_int^2 + disc_ext^2)
#   cd: |z_obs - E[f(x)]| > stdev * sqrt(var + disc^2)      (stdev = 3)
#   ce: emulator implausibility vs simulator implausibility, both against the target
# (disc_int = disc_ext = 0 for these emulators — checked and reported per sim.)
#
# targets are read directly from results/hmer_weekly/targets_sim{S}.csv. they are not
# reconstructed here. the precedent 14_hm_check_nroy_vs_josh.R rebuilt its own targets
# internally (5 monthly bins x 6 strata, log-transformed, flat sigma_model=1.0); doing
# that here would silently score against the wrong targets, since the weekly strand
# uses 21 weeks x 6 strata on raw prevalence with
# sigma_target = sqrt(binom_se^2 + (0.10*val)^2 + 0.002^2).
#
# memory: reads the per-target emulators from ems_sim{S}/ one at A time (~66 MB each)
# rather than the 8.6 GB combined emulators_wave1_sim{S}.rds (which needs ~29 GB
# resident — measured on the build job). the per-target files are the exact objects
# the combined file was assembled from (hmw_3 line 143 concatenates precisely these),
# so this is bit-identical, just streamed. use --combined to force the combined file.
#
# crash-safe: each target appends its row to valdiag_sim{S}.csv as it finishes; a
# rerun skips targets already present and resumes from the first missing one.
#
# usage: Rscript hmw_4_diagnostics.R SIM [max_VAL=0] [SMOKE=0] [SOURCE=ems]
#   max_VAL 0 = use the whole ~8,000-row validation fold; >0 = subsample (smoke only)
#   SOURCE  ems = stream per-target files (default) | combined = load the 8.6 GB rds
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages(library(hmer))

# pin reticulate to the project conda env
# see hmw_5_nroy.R for the full note: without this, reticulate auto-provisions an
# ephemeral uv-managed interpreter rather than cis_likelihood_emulation. np$load below
# works either way, so pin it for determinism rather than because it currently breaks.
bind_project_python <- function() {
  if (nzchar(Sys.getenv("RETICULATE_PYTHON"))) return(invisible(NULL))
  cp <- Sys.getenv("CONDA_PREFIX")
  if (!nzchar(cp))
    stop("FATAL: CONDA_PREFIX unset — `conda activate cis_likelihood_emulation` first.")
  py <- file.path(cp, "bin", "python")
  if (!file.exists(py)) stop("FATAL: no interpreter at ", py)
  Sys.setenv(RETICULATE_PYTHON = py)
  invisible(py)
}
bind_project_python()

args <- commandArgs(trailingOnly = TRUE)
SIM <- as.integer(args[1])
MAX_VAL <- if (length(args) >= 2) as.integer(args[2]) else 0L
SMOKE <- if (length(args) >= 3) as.integer(args[3]) else 0L
SOURCE <- if (length(args) >= 4) args[4] else "ems"
stopifnot(SIM %in% c(74L, 58L, 2L), SOURCE %in% c("ems", "combined"))

OUT_DIR <- "results/hmer_weekly"
tag <- if (SMOKE == 1) "_smoke" else ""
CUTOFF <- 3      # implausibility cutoff, locked
SE_STD <- 3      # |standardised error| > 3 = emulator-invalid (hmer's convention)

# verdict thresholds on the se-failure rate. under a correctly-specified emulator the
# standardised errors are ~N(0,1), so P(|e| > 3) = 0.27%: a handful of exceedances in
# ~8,000 points is expected, a systematic excess is not.
WARN_FRAC <- 0.01
FAIL_FRAC <- 0.05

cat(sprintf("=== hmw_4 held-out diagnostics: sim=%d  max_val=%d  smoke=%d  source=%s ===\n",
            SIM, MAX_VAL, SMOKE, SOURCE))

# inputs
# inputs are always the production artefacts; only outputs carry the _smoke tag, so a
# smoke can never clobber a real result and never silently reads a stale smoke input.
split_path <- sprintf("%s/split_sim%d.rds", OUT_DIR, SIM)
tgt_path <- sprintf("%s/targets_sim%d.csv", OUT_DIR, SIM)
ems_dir <- sprintf("%s/ems_sim%d", OUT_DIR, SIM)
comb_path <- sprintf("%s/emulators_wave1_sim%d.rds", OUT_DIR, SIM)
out_path <- sprintf("%s/valdiag_sim%d%s.csv", OUT_DIR, SIM, tag)
for (p in c(split_path, tgt_path)) if (!file.exists(p)) stop("FATAL: missing ", p)

split <- readRDS(split_path)
stopifnot(!is.null(split$val_idx), !is.null(split$train_idx))
cat(sprintf("split: train=%d  val=%d  seed=%s  train_n=%s\n",
            length(split$train_idx), length(split$val_idx),
            split$seed, split$train_n))

# targets, direct from targets_sim{S}.csv
tg <- read.csv(tgt_path)
stopifnot(nrow(tg) == 126L, all(c("target", "val", "sigma_target") %in% names(tg)))
targets <- setNames(
  lapply(seq_len(nrow(tg)), function(i) list(val = tg$val[i], sigma = tg$sigma_target[i])),
  tg$target)
cat(sprintf("targets: %d from %s (val + sigma_target, no reconstruction)\n",
            length(targets), tgt_path))

# the 10,000-row design: params (mangled names) + the 126 outputs
# read.csv mangles pi[0] -> pi.0., which is exactly the naming hmw_3 trained against
# (verified: identical(make.names(raw_header), names(em$ranges)) is TRUE). the
# emulators index their inputs by name, so the mangling must be preserved, not undone.
np <- reticulate::import("numpy")
out <- np$load(sprintf("%s/wkprev_sim%d.npy", OUT_DIR, SIM))
params <- read.csv(sprintf("%s/wkprev_sim%d_params.csv", OUT_DIR, SIM))
stopifnot(nrow(out) == nrow(params), ncol(out) == 126L, ncol(params) == 31L)
colnames(out) <- tg$target
input_data <- cbind(params, as.data.frame(out))

val_idx <- split$val_idx
if (MAX_VAL > 0L && MAX_VAL < length(val_idx)) {
  set.seed(SIM)
  val_idx <- sort(sample(val_idx, MAX_VAL))
  cat(sprintf("SUBSAMPLED validation fold to %d rows (smoke)\n", length(val_idx)))
}
val_df <- input_data[val_idx, ]
cat(sprintf("validation fold: %d rows\n", nrow(val_df)))

# emulator accessor: stream or combined
if (SOURCE == "combined") {
  if (!file.exists(comb_path)) stop("FATAL: missing ", comb_path)
  cat(sprintf("loading combined %s (this needs ~29 GB resident)...\n", comb_path))
  ems_all <- readRDS(comb_path)
  cat(sprintf("  loaded %d emulators\n", length(ems_all)))
  get_em <- function(t) ems_all[[t]]
} else {
  if (!dir.exists(ems_dir)) stop("FATAL: missing ", ems_dir)
  get_em <- function(t) readRDS(file.path(ems_dir, sprintf("em_%s.rds", t)))
}

# resume
COLS <- c("target", "n_val", "holdout_r2", "holdout_rmse", "holdout_nrmse_sigma",
          "se_mean", "se_sd", "se_abs_max", "se_frac_gt3", "cd_frac_outside",
          "ce_misclass_frac", "ce_wrongly_excluded_frac", "disc_internal",
          "disc_external", "verdict")
done <- character(0)
if (file.exists(out_path)) {
  prev <- read.csv(out_path)
  if (nrow(prev) && identical(names(prev), COLS)) done <- prev$target
}
todo <- setdiff(tg$target, done)
cat(sprintf("resume: %d/%d targets already scored; scoring %d more\n",
            length(done), nrow(tg), length(todo)))
if (!length(done)) {
  write.table(as.data.frame(setNames(replicate(length(COLS), character(0), simplify = FALSE), COLS)),
              out_path, sep = ",", row.names = FALSE, col.names = TRUE, qmethod = "double")
}

# score each target
t0 <- Sys.time()
for (k in seq_along(todo)) {
  tname <- todo[k]
  em <- get_em(tname)
  stopifnot(identical(em$output_name, tname))

  # hmer's own diagnostics. get_diagnostic returns a data.frame of the validation
  # inputs plus the diagnostic column(s): "error" for se, "exp"/"unc" for cd,
  # "em"/"sim" implausibilities for ce.
  d_se <- get_diagnostic(em, targets, val_df, which_diag = "se")
  d_cd <- get_diagnostic(em, targets, val_df, which_diag = "cd", stdev = SE_STD)
  d_ce <- get_diagnostic(em, targets, val_df, which_diag = "ce")

  obs <- d_cd[[tname]]
  pred <- d_cd$exp
  sse <- sum((obs - pred)^2); sst <- sum((obs - mean(obs))^2)
  r2 <- if (sst > 0) 1 - sse / sst else NA_real_
  rmse <- sqrt(mean((obs - pred)^2))

  err <- d_se$error
  # cd: observation outside E +/- 3*sqrt(var) -> emulator over-confident there
  cd_out <- mean(obs > d_cd$exp + d_cd$unc | obs < d_cd$exp - d_cd$unc)
  # ce: does the emulator put a point on the same side of the cutoff as the simulator?
  # wrongly_excluded (em > cutoff while sim <= cutoff) is the failure that matters for
  # history matching -- it discards genuinely-plausible parameter space.
  ce_mis <- mean((d_ce$em > CUTOFF) != (d_ce$sim > CUTOFF))
  ce_wex <- mean(d_ce$em > CUTOFF & d_ce$sim <= CUTOFF)

  se_frac <- mean(abs(err) > SE_STD)
  verdict <- if (!is.finite(se_frac)) "FAIL"
             else if (se_frac > FAIL_FRAC) "FAIL"
             else if (se_frac > WARN_FRAC) "WARN" else "PASS"

  row <- data.frame(
    target = tname, n_val = nrow(val_df),
    holdout_r2 = r2, holdout_rmse = rmse,
    holdout_nrmse_sigma = rmse / tg$sigma_target[match(tname, tg$target)],
    se_mean = mean(err), se_sd = sd(err), se_abs_max = max(abs(err)),
    se_frac_gt3 = se_frac, cd_frac_outside = cd_out,
    ce_misclass_frac = ce_mis, ce_wrongly_excluded_frac = ce_wex,
    disc_internal = em$disc$internal, disc_external = em$disc$external,
    verdict = verdict, stringsAsFactors = FALSE)
  write.table(row, out_path, sep = ",", row.names = FALSE, col.names = FALSE,
              append = TRUE, qmethod = "double")

  if (k %% 10 == 0 || k == length(todo))
    cat(sprintf("  [%d/%d] %s  r2=%.3f  se_frac=%.4f  %s  (%.1f min)\n",
                length(done) + k, nrow(tg), tname, r2, se_frac, verdict,
                as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  rm(em, d_se, d_cd, d_ce); if (k %% 20 == 0) gc(verbose = FALSE)
}

# summary
res <- read.csv(out_path)
res <- res[order(match(res$target, tg$target)), ]
stopifnot(nrow(res) == nrow(tg))

cat(sprintf("\n--- HELD-OUT DIAGNOSTICS SUMMARY, sim%d (%d val rows) ---\n",
            SIM, res$n_val[1]))
cat(sprintf("  verdict: PASS %d / WARN %d / FAIL %d  (of %d targets)\n",
            sum(res$verdict == "PASS"), sum(res$verdict == "WARN"),
            sum(res$verdict == "FAIL"), nrow(res)))
cat(sprintf("  held-out R^2   [min, median, max] = [%.3f, %.3f, %.3f]\n",
            min(res$holdout_r2), median(res$holdout_r2), max(res$holdout_r2)))
cat(sprintf("  |std err| frac > 3 [min, median, max] = [%.4f, %.4f, %.4f]  (0.0027 expected)\n",
            min(res$se_frac_gt3), median(res$se_frac_gt3), max(res$se_frac_gt3)))
cat(sprintf("  std err mean [min, median, max] = [%+.3f, %+.3f, %+.3f]  (0 = unbiased)\n",
            min(res$se_mean), median(res$se_mean), max(res$se_mean)))
cat(sprintf("  std err sd   [min, median, max] = [%.3f, %.3f, %.3f]  (1 = calibrated; <1 = over-cautious)\n",
            min(res$se_sd), median(res$se_sd), max(res$se_sd)))
cat(sprintf("  RMSE / sigma_target [min, median, max] = [%.3f, %.3f, %.3f]  (<1 = emulator error below target noise)\n",
            min(res$holdout_nrmse_sigma), median(res$holdout_nrmse_sigma),
            max(res$holdout_nrmse_sigma)))
cat(sprintf("  classification misclass frac  [median, max] = [%.4f, %.4f]\n",
            median(res$ce_misclass_frac), max(res$ce_misclass_frac)))
cat(sprintf("  WRONGLY-EXCLUDED frac (em>%d, sim<=%d) [median, max] = [%.4f, %.4f]  <- HM safety\n",
            CUTOFF, CUTOFF, median(res$ce_wrongly_excluded_frac),
            max(res$ce_wrongly_excluded_frac)))

bad <- res[res$verdict != "PASS", ]
if (nrow(bad)) {
  cat(sprintf("\n  non-PASS targets (%d):\n", nrow(bad)))
  for (i in seq_len(nrow(bad)))
    cat(sprintf("    %-14s %-4s  r2=%+.3f  se_frac=%.4f  se_sd=%.3f  |e|max=%.1f  wrong_excl=%.4f\n",
                bad$target[i], bad$verdict[i], bad$holdout_r2[i], bad$se_frac_gt3[i],
                bad$se_sd[i], bad$se_abs_max[i], bad$ce_wrongly_excluded_frac[i]))
} else cat("\n  all 126 targets PASS\n")

cat(sprintf("\nwrote %s\n", out_path))
if (SMOKE == 0 && MAX_VAL == 0L)
  writeLines("done", sprintf("HMW4_DONE_sim%d.txt", SIM))
