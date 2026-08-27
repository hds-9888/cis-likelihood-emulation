#!/usr/bin/env Rscript
# probe (decision input, NOT a production artefact): does emulating LOG prevalence fix
# the truth miscalibration that hmw_6 exposed, and does it harm the targets that are
# currently fine?
#
# why A probe. the full rebuild is 126 targets x 3 sims at ~5.6 min/target (~24 h, and
# the last full build needed several 8 h resubmits). the transform choice has enough
# subtlety to be worth 2 h of evidence first.
#
# what hmw_6 established (results/hmer_weekly/truthdecomp_sim*.csv):
#   the week-0 emulators are wrong at the truth by 41.9 / 27.7 / 10.8 of their own sigma
#   on sims 74 / 58 / 2, all in the same direction (underprediction). fraction of targets
#   with |se_truth| > 3 is 0.310 / 0.087 / 0.048 against 0.0027 if calibrated. sims 58
#   and 2 kept the truth only because their absolute errors fall under the c0=0.002
#   discrepancy floor -- not because their emulators are sound.
#
# the diagnosis being tested. weekly prevalence spans ~5 orders of magnitude across the
# pool (sim74 w00_s2: 2.6e-8 median 1.3e-5 max 6.1e-3). A Bayes-linear emulator on the
# RAW scale fits the near-zero bulk -- held-out R^2 0.88, RMSE 0.05*sigma_target -- and
# is then confidently wrong wherever prevalence is large. on the log scale that same
# truth sits 1.2 units beyond a 12.4-unit range (~10%) instead of 3.3x beyond the max.
#
# transform design, and why the targets are NOT transformed:
#   * outputs: log(y), no offset. verified against disk: 0.00% exact zeros in all three
#     wkprev_sim{S}.npy, min positive 1.4e-9 / 5.0e-9 / 5.3e-10. so log is well defined
#     and no arbitrary c has to be justified.
#   * targets: left exactly as approved (f=0.10, c0=0.002). they cannot be pushed through
#     log anyway -- 7 targets on sim58 and 15 on sim2 have val == 0, where log(val) is
#     undefined and the delta method for sigma diverges. transforming them would also
#     relitigate an approved budget that hmw_6 has just exonerated (a perfect emulator
#     clears the truth on all three sims: max I_perfect 2.54 / 2.45 / 1.78, 0/126 over
#     cutoff).
#   * so implausibility is computed on the RAW scale by back-transforming the log
#     emulator's moments through the lognormal:
#         E_raw   = exp(m + v/2)
#         var_raw = (exp(v) - 1) * exp(2m + v)
#     this is an approximation -- the back-transformed predictive is skewed, and the
#     Gaussian implausibility treats it as symmetric. it is also exactly the
#     exp(mu + sigma^2/2) inflation the project flags as a hazard elsewhere, so the probe
#     reports the inflation factor per target rather than assuming it is benign.
#
# metrics (raw emulator vs log emulator, same targets, same split, same TRAIN_N):
#   se_truth       - the emulator's standardised error at the truth on its own scale.
#                    this is the headline: -41.9 on raw w00_s2 is the number to beat.
#   I_truth        - implausibility at the truth, raw scale, vs the untransformed target.
#   holdout_se_*   - calibration on the held-out fold, on the emulator's own scale.
#   holdout_rmse_raw / _nsig - held-out error back on the RAW prevalence scale, so raw
#                    and log emulators are compared on one common ruler. without this the
#                    two RMSEs are in different units and not comparable.
#   lognormal_infl - var_raw^0.5 / (E_raw * sqrt(v)), the skew-inflation the back-transform
#                    introduces. flags the hazard rather than hiding it.
#
# control WEEKS are the point. week 0 is the failure; weeks 9 and 17 are included because
# a transform that fixes week 0 and wrecks the currently-acceptable weeks is not a fix.
# week 17 is among the worst-fitted on the raw scale (held-out R^2 ~0.35) and week 9 is
# mid-range and healthy.
#
# read-only w.r.t. production: writes only results/hmer_weekly/logprobe_sim{S}.csv and
# per-target emulators under results/hmer_weekly/_logprobe_ems_sim{S}/. touches no
# ems_sim{S}/, no emdiag, no truthdecomp, no valdiag.
#
# usage: Rscript _hmw_logscale_probe.R SIM [WEEKS=0,9,17] [STRATA=0,2,4] [TRAIN_N=2000]
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(reticulate); library(hmer) })

bind_project_python <- function() {
  if (nzchar(Sys.getenv("RETICULATE_PYTHON"))) return(invisible(NULL))
  cp <- Sys.getenv("CONDA_PREFIX")
  if (!nzchar(cp)) stop("FATAL: CONDA_PREFIX unset — activate cis_likelihood_emulation.")
  py <- file.path(cp, "bin", "python")
  if (!file.exists(py)) stop("FATAL: no interpreter at ", py)
  Sys.setenv(RETICULATE_PYTHON = py); invisible(py)
}
bind_project_python()

args <- commandArgs(trailingOnly = TRUE)
SIM <- as.integer(args[1])
WEEKS <- if (length(args) >= 2) as.integer(strsplit(args[2], ",")[[1]]) else c(0L, 9L, 17L)
STRATA <- if (length(args) >= 3) as.integer(strsplit(args[3], ",")[[1]]) else c(0L, 2L, 4L)
TRAIN_N <- if (length(args) >= 4) as.integer(args[4]) else 2000L
stopifnot(SIM %in% c(74L, 58L, 2L))

OUT_DIR <- "results/hmer_weekly"
EMS_DIR <- sprintf("%s/_logprobe_ems_sim%d", OUT_DIR, SIM)
out_path <- sprintf("%s/logprobe_sim%d.csv", OUT_DIR, SIM)
dir.create(EMS_DIR, showWarnings = FALSE, recursive = TRUE)
CUTOFF <- 3

cat(sprintf("=== log-scale probe: sim=%d  weeks=[%s]  strata=[%s]  TRAIN_N=%d ===\n",
            SIM, paste(WEEKS, collapse = ","), paste(STRATA, collapse = ","), TRAIN_N))

# data: identical loading + split to hmw_3 (so the comparison is like-for-like)
np <- import("numpy")
out <- np$load(sprintf("%s/wkprev_sim%d.npy", OUT_DIR, SIM))
params <- read.csv(sprintf("%s/wkprev_sim%d_params.csv", OUT_DIR, SIM))
stopifnot(nrow(out) == nrow(params), ncol(out) == 126L, ncol(params) == 31L)
tnames <- as.vector(t(outer(0:20, 0:5, function(w, s) sprintf("prev_w%02d_s%d", w, s))))
colnames(out) <- tnames
pnames <- colnames(params)
ranges <- setNames(lapply(params, function(x) c(min(x), max(x))), pnames)

# hmw_3's split, reproduced exactly: set.seed(SIM) then sample(). any drift here would
# make the probe's held-out numbers incomparable to valdiag/emdiag.
set.seed(SIM)
train_idx <- sort(sample(seq_len(nrow(params)), TRAIN_N))
val_idx <- setdiff(seq_len(nrow(params)), train_idx)
split_ref <- readRDS(sprintf("%s/split_sim%d.rds", OUT_DIR, SIM))
# the guard applies only at the production TRAIN_N, because that is the only setting at
# which the probe claims to be like-for-like with emdiag/valdiag. A reduced TRAIN_N is a
# correctness smoke, not a comparison, so it must not be silently accepted as one.
if (TRAIN_N == length(split_ref$train_idx)) {
  if (!identical(train_idx, as.integer(split_ref$train_idx)) &&
      !isTRUE(all.equal(train_idx, split_ref$train_idx)))
    stop("FATAL: probe split != split_sim", SIM, ".rds — the comparison would not be ",
         "like-for-like against emdiag/valdiag. Refusing.")
  cat(sprintf("split reproduces split_sim%d.rds: train=%d val=%d OK\n",
              SIM, length(train_idx), length(val_idx)))
} else {
  cat(sprintf("*** TRAIN_N=%d != production %d — SMOKE ONLY. Numbers are NOT comparable\n",
              TRAIN_N, length(split_ref$train_idx)))
  cat("*** to emdiag/valdiag/truthdecomp and must not be quoted as a probe result.\n")
}

# truth + the simulator's own output at the truth (same block as hmw_6)
py_run_string(sprintf('
import sys, json, warnings
warnings.filterwarnings("ignore")
for p in (".", "CIS-seir/sim_study_EoE_fixed", "CIS-seir"):
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, pandas as pd
import _hmw_common as H
from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS, N_DAYS, N_STRATA
_d = pd.read_csv("data/sim_output.csv", dtype={"age": "string"},
                 parse_dates=["date"], index_col=0)
_ds = _d[_d["sim"] == %d]
_lp = PROBABILISTIC_MODEL_CLASS(model,
        _ds["obs_positives"].to_numpy().reshape((N_DAYS, N_STRATA)),
        _ds["num_tests"].to_numpy().reshape((N_DAYS, N_STRATA)), PRIORS)
truth_names = list(_lp.get_param_names())
truth_vals = [float(x) for x in _lp.param_value_dict_to_array(json.load(open("data/sim_params.json"))[%d])]
model_weekly = [float(v) for v in H.flatten(
    H.weekly_tests_weighted(_ds["prevalence"].to_numpy(), _ds["num_tests"].to_numpy()))]
model_names = list(H.target_names())
', SIM, SIM))
truth_names <- py$truth_names
truth_vals <- as.numeric(py$truth_vals)
model_weekly <- as.numeric(py$model_weekly)
if (!identical(make.names(truth_names), pnames))
  stop("FATAL: truth names != emulator inputs — refusing to score permuted coordinates.")
if (!identical(py$model_names, tnames))
  stop("FATAL: target order mismatch — refusing to pair mismatched simulator outputs.")
truth_df <- as.data.frame(setNames(as.list(truth_vals), pnames))
cat("guards: truth names + target order OK\n")

tg <- read.csv(sprintf("%s/targets_sim%d.csv", OUT_DIR, SIM))
stopifnot(nrow(tg) == 126L)

probe_targets <- as.vector(t(outer(WEEKS, STRATA,
                                   function(w, s) sprintf("prev_w%02d_s%d", w, s))))
cat(sprintf("probing %d targets: %s\n", length(probe_targets),
            paste(probe_targets, collapse = " ")))

# build + score one (target, scale) cell
score_cell <- function(tname, scale) {
  i <- match(tname, tnames)
  y <- out[, i]
  yt <- if (scale == "log") log(y) else y
  stopifnot(all(is.finite(yt)))

  df <- cbind(params, setNames(data.frame(yt), tname))
  t0 <- Sys.time()
  em <- emulator_from_data(df[train_idx, ], output_names = tname, ranges = ranges)[[1]]
  bt <- as.numeric(difftime(Sys.time(), t0, units = "mins"))

  saveRDS(em, file.path(EMS_DIR, sprintf("em_%s_%s.rds", scale, tname)))

  di <- em$disc$internal; de <- em$disc$external; d2 <- di^2 + de^2

  # at the truth
  m_t <- as.numeric(em$get_exp(truth_df))
  v_t <- as.numeric(em$get_cov(truth_df)) + d2
  mw <- model_weekly[i]
  # se on the emulator's own scale = its own calibration claim
  se_truth <- (m_t - if (scale == "log") log(mw) else mw) / sqrt(v_t)
  # back to RAW for implausibility against the untransformed target
  if (scale == "log") {
    E_raw <- exp(m_t + v_t / 2)
    Var_raw <- (exp(v_t) - 1) * exp(2 * m_t + v_t)
    infl <- sqrt(Var_raw) / (E_raw * sqrt(v_t))   # skew inflation vs delta-method
  } else {
    E_raw <- m_t; Var_raw <- v_t; infl <- 1
  }
  sg <- tg$sigma_target[i]
  I_tr <- abs(E_raw - tg$val[i]) / sqrt(Var_raw + sg^2)

  # held-out fold
  vdf <- df[val_idx, ]
  m_v <- as.numeric(em$get_exp(vdf))
  v_v <- as.numeric(em$get_cov(vdf)) + d2
  se_v <- (m_v - yt[val_idx]) / sqrt(v_v)
  # common ruler: back on the RAW prevalence scale for both scales
  Ev_raw <- if (scale == "log") exp(m_v + v_v / 2) else m_v
  rmse_raw <- sqrt(mean((Ev_raw - y[val_idx])^2))

  data.frame(
    target = tname, week = tg$week[i], stratum = tg$stratum[i], scale = scale,
    n_active = sum(em$active_vars), build_min = bt,
    val = tg$val[i], sigma_target = sg, model_weekly = mw,
    em_exp_raw = E_raw, em_sd_raw = sqrt(Var_raw),
    se_truth = se_truth, I_truth = I_tr, lognormal_infl = infl,
    holdout_se_mean = mean(se_v), holdout_se_sd = sd(se_v),
    holdout_se_absmax = max(abs(se_v)), holdout_se_frac_gt3 = mean(abs(se_v) > 3),
    holdout_rmse_raw = rmse_raw, holdout_rmse_nsig = rmse_raw / sg,
    stringsAsFactors = FALSE)
}

# resume-safe loop over (target, scale)
cells <- expand.grid(target = probe_targets, scale = c("raw", "log"),
                     stringsAsFactors = FALSE)
done <- character(0)
if (file.exists(out_path)) {
  prev <- read.csv(out_path)
  if (nrow(prev)) done <- paste(prev$target, prev$scale)
}
first <- !file.exists(out_path)
t0 <- Sys.time()
for (k in seq_len(nrow(cells))) {
  key <- paste(cells$target[k], cells$scale[k])
  if (key %in% done) next
  row <- score_cell(cells$target[k], cells$scale[k])
  write.table(row, out_path, sep = ",", row.names = FALSE, col.names = first,
              append = !first, qmethod = "double")
  first <- FALSE
  cat(sprintf(paste0("  [%2d/%2d] %-13s %-3s  se_truth=%+9.2f  I=%6.3f  hold_se_sd=%5.2f",
                     "  rmse/sig=%7.3f  (%.1f min build, %.1f total)\n"),
              k, nrow(cells), row$target, row$scale, row$se_truth, row$I_truth,
              row$holdout_se_sd, row$holdout_rmse_nsig, row$build_min,
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}

# verdict
r <- read.csv(out_path)
w <- reshape(r[, c("target", "week", "scale", "se_truth", "I_truth",
                   "holdout_se_sd", "holdout_rmse_nsig", "lognormal_infl")],
             idvar = c("target", "week"), timevar = "scale", direction = "wide")
cat("\n--- RAW vs LOG, per target ---\n")
cat(sprintf("%-13s %10s %10s | %8s %8s | %9s %9s | %8s\n", "target",
            "se_raw", "se_log", "I_raw", "I_log", "rmse/s_raw", "rmse/s_log", "infl_log"))
for (j in order(w$week, w$target))
  cat(sprintf("%-13s %10.2f %10.2f | %8.3f %8.3f | %9.3f %9.3f | %8.2f\n",
              w$target[j], w$se_truth.raw[j], w$se_truth.log[j],
              w$I_truth.raw[j], w$I_truth.log[j],
              w$holdout_rmse_nsig.raw[j], w$holdout_rmse_nsig.log[j],
              w$lognormal_infl.log[j]))
cat(sprintf("\n  max |se_truth|:  raw %8.2f  ->  log %8.2f\n",
            max(abs(w$se_truth.raw)), max(abs(w$se_truth.log))))
cat(sprintf("  max I_truth:     raw %8.3f  ->  log %8.3f   (cutoff %d)\n",
            max(w$I_truth.raw), max(w$I_truth.log), CUTOFF))
cat(sprintf("  median held-out RMSE/sigma_target: raw %.3f -> log %.3f\n",
            median(w$holdout_rmse_nsig.raw), median(w$holdout_rmse_nsig.log)))
cat(sprintf("  worst lognormal inflation factor: %.2f\n", max(w$lognormal_infl.log)))
cat(sprintf("\nwrote %s\n", out_path))
