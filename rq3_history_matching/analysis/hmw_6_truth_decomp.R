#!/usr/bin/env Rscript
# layer-1 HM, step 6: per-target DECOMPOSITION of the implausibility AT the TRUTH.
#
# why this exists. hmw_5 reported only a scalar per sim (nth_implausible at the truth)
# plus the worst 5 targets. on sim74 that scalar was I=4.291 with 7/126 targets over the
# cutoff and an empty NROY (grid min implausibility 3.801 — the emulators exclude the
# whole prior box). two facts already on disk make that a contradiction worth resolving:
#
#   (a) A PERFECT emulator retains the truth comfortably. using the noiseless model
#       prevalence in data/sim_output.csv (the simulator's own output AT the truth),
#       I_perfect = |model - val|/sigma_target has max 2.54 / 2.45 / 1.78 on sims
#       74 / 58 / 2 and 0/126 over the cutoff everywhere. so the discrepancy budget
#       (f=0.10, c0=0.002) is not too tight, and the exclusion is emulator error.
#   (b) the excluding emulators validate well. in valdiag_sim74_smoke.csv the week-0/1
#       targets have held-out R^2 ~0.88 and RMSE only 5-16% of sigma_target — the best
#       of the 126 — while the genuinely poor emulators (weeks 16-18, RMSE up to 6.1x
#       sigma_target) do not exclude the truth.
#
# so an emulator whose typical held-out error is ~0.05 sigma misses the truth by ~4.3
# sigma. the truth is an outlier relative to a validation fold drawn from the same LHS
# design. this script measures that directly, in two parts:
#
#   part 1 - per-target decomposition at the truth. for each of the 126 emulators:
#     em_exp, em_var, model_weekly (the simulator's true output at the truth), and
#       se_truth = (em_exp - model_weekly) / sqrt(em_var + disc_int^2 + disc_ext^2)
#     se_truth is the emulator's own standardised error at the truth, defined exactly as
#     hmer's get_diagnostic(which_diag="se") defines it on the validation fold (that
#     diagnostic scores E[f(x)] against the SIMULATOR's value at x, not against the
#     observation). so se_truth is directly comparable, target by target, to the se
#     columns hmw_4 writes to valdiag_sim{S}.csv. that comparison is the whole point:
#     it asks "is the truth a point this emulator handles like any other?"
#     implausibility is computed both manually and via em$implausibility(), and the two
#     are asserted equal — the formula is hmer's, verified, not reimplemented.
#
#   part 2 - geometry. is the truth unlike the design points? reports, in the unit box
#     u = (x - lo)/(hi - lo): the truth's per-parameter position, how many coordinates
#     fall outside [0,1] (out of the emulators' box entirely), and the truth's
#     nearest-neighbour distance to the training rows against the same NN distance for
#     validation rows. in 31 dimensions an LHS validation point is exchangeable with a
#     training point, whereas the truth is a single specific vector; if its NN distance
#     sits far out in that reference distribution, the validation fold was systematically
#     flattering the emulator at exactly the point history matching depends on.
#
# assumption, stated because it is load-bearing and not verified here: that
# sim_output.csv's `prevalence` column for sim S is the model prevalence generated at
# data/sim_params.json[S] — i.e. that model_weekly really is the simulator's output at
# the truth. that is what makes se_truth an emulator error rather than a mixture of
# emulator error and data-generation mismatch. it is the same assumption hmw_5's
# truth-containment check already relies on. it can be closed with one simulator call at
# the truth; until then treat se_truth as [verify]-flagged.
#
# read-only w.r.t. every existing artefact. writes only:
#   results/hmer_weekly/truthdecomp_sim{S}.csv      (126 rows, appended per target)
#   results/hmer_weekly/truthgeom_sim{S}.csv        (31 rows, one per parameter)
#
# memory: streams ems_sim{S}/em_*.rds one at a time (~66 MB each), never the 8.1 GB
# combined file, and evaluates a single point per emulator — so this is disk-read bound,
# not compute bound.
#
# crash-safe: each target appends its row as it finishes; a rerun resumes from the first
# missing target.
#
# usage: Rscript hmw_6_truth_decomp.R SIM [SMOKE=0] [N_VAL_REF=1000]
#   SMOKE 1     = first 6 targets only, outputs carry a _smoke tag
#   N_VAL_REF   = validation rows subsampled for the NN-distance reference distribution
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages(library(hmer))

# pin reticulate to the project conda env (same guard as hmw_4 / hmw_5)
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
SMOKE <- if (length(args) >= 2) as.integer(args[2]) else 0L
N_VAL_REF <- if (length(args) >= 3) as.integer(args[3]) else 1000L
stopifnot(SIM %in% c(74L, 58L, 2L))

OUT_DIR <- "results/hmer_weekly"
tag <- if (SMOKE == 1) "_smoke" else ""
CUTOFF <- 3      # locked, matches hmw_5

cat(sprintf("=== hmw_6 truth decomposition: sim=%d  smoke=%d ===\n", SIM, SMOKE))

# inputs (production artefacts; only outputs carry the smoke tag)
tgt_path <- sprintf("%s/targets_sim%d.csv", OUT_DIR, SIM)
split_path <- sprintf("%s/split_sim%d.rds", OUT_DIR, SIM)
ems_dir <- sprintf("%s/ems_sim%d", OUT_DIR, SIM)
pool_path <- sprintf("%s/wkprev_sim%d_params.csv", OUT_DIR, SIM)
out_path <- sprintf("%s/truthdecomp_sim%d%s.csv", OUT_DIR, SIM, tag)
geom_path <- sprintf("%s/truthgeom_sim%d%s.csv", OUT_DIR, SIM, tag)
for (p in c(tgt_path, split_path, pool_path)) if (!file.exists(p)) stop("FATAL: missing ", p)
if (!dir.exists(ems_dir)) stop("FATAL: missing ", ems_dir)

tg <- read.csv(tgt_path)
stopifnot(nrow(tg) == 126L, all(c("target", "val", "sigma_target") %in% names(tg)))

# ranges come from the emulators themselves (same rule as hmw_5): the box the emulators
# are actually valid over, with no chance of drift from a re-derived bound.
em1 <- readRDS(file.path(ems_dir, sprintf("em_%s.rds", tg$target[1])))
ranges <- em1$ranges
pnames <- names(ranges)
stopifnot(length(ranges) == 31L)
lo <- vapply(ranges, `[`, numeric(1), 1)
hi <- vapply(ranges, `[`, numeric(1), 2)
rm(em1)

poolP <- read.csv(pool_path)
stopifnot(identical(names(poolP), pnames), ncol(poolP) == 31L)
pool_lo <- vapply(poolP, min, numeric(1)); pool_hi <- vapply(poolP, max, numeric(1))
if (!isTRUE(all.equal(unname(pool_lo), unname(lo), tolerance = 1e-12)) ||
    !isTRUE(all.equal(unname(pool_hi), unname(hi), tolerance = 1e-12)))
  stop("FATAL: emulator ranges disagree with the training-pool min/max.")
cat("  bounds cross-check: em$ranges == wkprev_sim*_params.csv column min/max OK\n")

split <- readRDS(split_path)
stopifnot(!is.null(split$train_idx), !is.null(split$val_idx))
cat(sprintf("  split: train=%d  val=%d\n", length(split$train_idx), length(split$val_idx)))

# TRUE THETA + the simulator's own output at the truth
# truth decoding is byte-for-byte hmw_5's block (same decoder, same guards). the added
# piece is model_weekly: _hmw_common's num_tests-weighted weekly mean of the daily model
# prevalence — the same aggregation operator hmw_2 used to build the emulator training
# outputs, so model_weekly is exactly the quantity these emulators predict.
cat("\n--- true theta + simulator output at the truth ---\n")
cat(sprintf("  python: %s\n", reticulate::py_config()$python))
for (m in c("numpy", "pandas"))
  if (!reticulate::py_module_available(m))
    stop("FATAL: reticulate python has no '", m, "' — it is not the project env.\n",
         "  bound to: ", reticulate::py_config()$python)
reticulate::py_run_string(sprintf('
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
truth_names <- reticulate::py$truth_names
truth_vals <- as.numeric(reticulate::py$truth_vals)
model_weekly <- as.numeric(reticulate::py$model_weekly)
model_names <- reticulate::py$model_names
stopifnot(length(truth_vals) == 31L, length(truth_names) == 31L,
          length(model_weekly) == 126L)

# guard 1: truth coordinates must be in the emulators' input order, else we would be
# scoring the truth at permuted coordinates and getting a confident, meaningless answer.
if (!identical(make.names(truth_names), pnames))
  stop("FATAL: true-theta parameter names do not match emulator inputs.\n",
       "  REFUSING to score the truth at possibly-permuted coordinates.")
cat("  name/order guard: decoder names == emulator input names (31/31) OK\n")

# guard 2: the model_weekly vector must be in the same target order as targets_sim{S}.csv,
# else every se_truth would pair an emulator with another target's simulator value.
if (!identical(model_names, tg$target))
  stop("FATAL: _hmw_common target order != targets_sim", SIM, ".csv order.\n",
       "  REFUSING to pair emulators with mismatched simulator outputs.")
cat("  target/order guard: H.target_names() == targets_sim*.csv order (126/126) OK\n")

truth_df <- as.data.frame(setNames(as.list(truth_vals), pnames))

# part 2: geometry
# done first: it is cheap, and if the truth is out of the box the decomposition below
# must be read as an extrapolation (hmw_5 found exactly that on sim2, param pi.4.).
u_truth <- (truth_vals - lo) / (hi - lo)
oob <- which(u_truth < 0 | u_truth > 1)
cat(sprintf("\n--- geometry: truth vs the training design (unit box u=(x-lo)/(hi-lo)) ---\n"))
cat(sprintf("  coordinates OUTSIDE the emulator box: %d/31%s\n", length(oob),
            if (length(oob)) sprintf("  [%s]", paste(pnames[oob], collapse = ", ")) else ""))
cat(sprintf("  u_truth: min=%.3f  median=%.3f  max=%.3f\n",
            min(u_truth), median(u_truth), max(u_truth)))

Uo <- as.matrix(sweep(sweep(poolP, 2, lo, "-"), 2, hi - lo, "/"))
Utr <- Uo[split$train_idx, , drop = FALSE]
nn_to_train <- function(V, T_) {
  # min Euclidean distance from each row of V to the rows of T_, chunked
  tn <- rowSums(T_^2)
  out <- numeric(nrow(V))
  for (i0 in seq(1, nrow(V), by = 512)) {
    i1 <- min(i0 + 511, nrow(V))
    Vc <- V[i0:i1, , drop = FALSE]
    d2 <- outer(rowSums(Vc^2), tn, "+") - 2 * (Vc %*% t(T_))
    out[i0:i1] <- sqrt(pmax(apply(d2, 1, min), 0))
  }
  out
}
val_idx_ref <- split$val_idx
if (N_VAL_REF > 0L && N_VAL_REF < length(val_idx_ref)) {
  set.seed(SIM); val_idx_ref <- sort(sample(val_idx_ref, N_VAL_REF))
}
d_truth <- nn_to_train(matrix(u_truth, nrow = 1), Utr)[1]
d_val <- nn_to_train(Uo[val_idx_ref, , drop = FALSE], Utr)
pct <- mean(d_val < d_truth)
cat(sprintf("  NN distance to the %d training rows (31-d unit box):\n", nrow(Utr)))
cat(sprintf("    truth      = %.4f\n", d_truth))
cat(sprintf("    validation = [min %.4f, median %.4f, max %.4f]  (n=%d)\n",
            min(d_val), median(d_val), max(d_val), length(d_val)))
cat(sprintf("    => the truth is further from the design than %.1f%% of validation rows\n",
            100 * pct))
write.csv(data.frame(param = pnames, lo = unname(lo), hi = unname(hi),
                     truth = truth_vals, u_truth = unname(u_truth),
                     out_of_box = seq_along(pnames) %in% oob),
          geom_path, row.names = FALSE)
cat(sprintf("  wrote %s\n", geom_path))

# part 1: per-target decomposition
COLS <- c("target", "week", "stratum", "val", "sigma_target", "model_weekly",
          "em_exp", "em_var", "em_sd_pred", "em_err", "se_truth",
          "I_manual", "I_hmer", "I_perfect", "disc_internal", "disc_external")
use_targets <- if (SMOKE == 1) head(tg$target, 6) else tg$target
done <- character(0)
if (file.exists(out_path)) {
  prev <- read.csv(out_path)
  if (nrow(prev) && identical(names(prev), COLS)) done <- prev$target
}
todo <- setdiff(use_targets, done)
cat(sprintf("\nresume: %d/%d done; scoring %d more\n",
            length(done), length(use_targets), length(todo)))
if (!length(done))
  write.table(as.data.frame(setNames(replicate(length(COLS), character(0),
                                               simplify = FALSE), COLS)),
              out_path, sep = ",", row.names = FALSE, col.names = TRUE,
              qmethod = "double")

t0 <- Sys.time()
for (k in seq_along(todo)) {
  tname <- todo[k]
  i <- match(tname, tg$target)
  em <- readRDS(file.path(ems_dir, sprintf("em_%s.rds", tname)))
  stopifnot(identical(em$output_name, tname))

  ex <- as.numeric(em$get_exp(truth_df))
  vr <- as.numeric(em$get_cov(truth_df))
  di <- em$disc$internal; de <- em$disc$external
  sdp <- sqrt(vr + di^2 + de^2)                       # emulator SD incl. discrepancy

  z <- list(val = tg$val[i], sigma = tg$sigma_target[i])
  # manual implausibility, then hmer's own — asserted equal rather than reimplemented
  I_man <- abs(ex - z$val) / sqrt(vr + di^2 + de^2 + z$sigma^2)
  I_hmer <- as.numeric(em$implausibility(truth_df, z = z))
  if (!isTRUE(all.equal(I_man, I_hmer, tolerance = 1e-8)))
    stop(sprintf("FATAL: implausibility mismatch on %s: manual=%.10f hmer=%.10f\n",
                 tname, I_man, I_hmer),
         "  the manual formula does not reproduce hmer's — refusing to report either.")

  row <- data.frame(
    target = tname, week = tg$week[i], stratum = tg$stratum[i],
    val = z$val, sigma_target = z$sigma, model_weekly = model_weekly[i],
    em_exp = ex, em_var = vr, em_sd_pred = sdp,
    em_err = ex - model_weekly[i],
    se_truth = (ex - model_weekly[i]) / sdp,
    I_manual = I_man, I_hmer = I_hmer,
    I_perfect = abs(model_weekly[i] - z$val) / z$sigma,
    disc_internal = di, disc_external = de, stringsAsFactors = FALSE)
  write.table(row, out_path, sep = ",", row.names = FALSE, col.names = FALSE,
              append = TRUE, qmethod = "double")

  if (k %% 20 == 0 || k == length(todo))
    cat(sprintf("  [%d/%d] %s  I=%.3f  se_truth=%+.2f  (%.1f min)\n",
                length(done) + k, length(use_targets), tname, I_man,
                row$se_truth, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  rm(em); if (k %% 20 == 0) gc(verbose = FALSE)
}

# summary
res <- read.csv(out_path)
res <- res[order(match(res$target, tg$target)), ]

cat(sprintf("\n--- TRUTH DECOMPOSITION, sim%d (%d targets) ---\n", SIM, nrow(res)))
cat(sprintf("  nth_implausible(n=1) at truth = max I = %.4f   cutoff = %d  => %s\n",
            max(res$I_manual), CUTOFF,
            if (max(res$I_manual) <= CUTOFF) "TRUTH RETAINED" else "TRUTH EXCLUDED"))
cat(sprintf("  targets over cutoff: %d/%d   median I = %.3f\n",
            sum(res$I_manual > CUTOFF), nrow(res), median(res$I_manual)))
cat(sprintf("  PERFECT-emulator counterpart: max I_perfect = %.3f, over cutoff %d/%d\n",
            max(res$I_perfect), sum(res$I_perfect > CUTOFF), nrow(res)))
cat(sprintf("  se_truth (emulator's own standardised error AT the truth):\n"))
cat(sprintf("    mean=%+.3f  sd=%.3f  |max|=%.2f   frac |se|>3 = %.4f  (0.0027 if calibrated)\n",
            mean(res$se_truth), sd(res$se_truth), max(abs(res$se_truth)),
            mean(abs(res$se_truth) > 3)))

over <- res[res$I_manual > CUTOFF, ]
if (nrow(over)) {
  cat(sprintf("\n  ALL %d targets over the cutoff at the truth:\n", nrow(over)))
  cat(sprintf("    %-14s %8s %9s %9s %8s %8s %8s %9s\n",
              "target", "I", "val", "model", "em_exp", "em_sd", "se_truth", "I_perfect"))
  for (j in order(-over$I_manual))
    cat(sprintf("    %-14s %8.3f %9.5f %9.5f %8.5f %8.5f %+8.2f %9.3f\n",
                over$target[j], over$I_manual[j], over$val[j], over$model_weekly[j],
                over$em_exp[j], over$em_sd_pred[j], over$se_truth[j], over$I_perfect[j]))
} else cat("\n  no target exceeds the cutoff at the truth\n")

cat(sprintf("\nwrote %s\n", out_path))
if (SMOKE == 0) writeLines("done", sprintf("HMW6_DONE_sim%d.txt", SIM))
