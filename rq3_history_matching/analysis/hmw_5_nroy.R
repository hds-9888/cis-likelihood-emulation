#!/usr/bin/env Rscript
# layer-1 HM, step 5: implausibility sweep -> NROY, plus the TRUE-THETA containment
# check that is the point of the whole exercise.
#
# locked decisions (do not relitigate here): cutoff I <= 3, nth_implausible(n = 1),
# NROY grid = 50,000 points.
#
# two outputs:
#   nroy_wave1_sim{S}.csv        surviving grid points (31 params, emulator naming)
#   nroy_truth_check_sim{S}.csv  implausibility at the known TRUE THETA + in/out flag
#
# the truth check is the honest version of the precedent 14_hm_check_nroy_vs_josh.R.
# that script asked "does NROY retain the reference posterior?" -- a check against a
# posterior we generated ourselves. these are synthetic sims, so the generating theta
# is known exactly (data/sim_params.json), and "does NROY retain the TRUTH?" is the
# stronger and more direct claim. both are worth having; this script does the truth
# one, and reports the per-target implausibility decomposition so a failure is
# attributable to specific weekly targets rather than being a bare verdict.
#
# targets are read directly from targets_sim{S}.csv -- never reconstructed. see the
# header of hmw_4_diagnostics.R for why the precedent's internal reconstruction (5
# monthly bins, log-transformed, flat sigma_model = 1.0) must not be reused here.
#
# grid bounds come from the emulators themselves: em$ranges, which hmw_3 set to the
# per-parameter min/max of the full 10,000-row training pool (hmw_3 line 38). using
# the emulators' own ranges rather than re-deriving bounds guarantees the sweep covers
# exactly the box the emulators are valid over, with no chance of drift.
#
# memory: nth_implausible needs all 126 emulators resident -- the combined .rds is
# 8.6 GB on disk and ~29 GB resident (measured on the build job), so this needs
# --mem=48G. the grid is chunked (default 5,000 points) to bound the per-call
# allocation and to give progress logging and crash-safe resume; chunking does not
# reduce the emulator footprint, which is the floor.
#
# crash-safe: per-chunk implausibility vectors are written to imp_chunks_sim{S}/ as
# they complete (tmp+rename); a rerun regenerates the identical seeded grid and skips
# chunks already on disk.
#
# usage: Rscript hmw_5_nroy.R SIM [N_grid=50000] [CHUNK=5000] [SMOKE=0] [N_EMS=0]
#   N_EMS 0 = the real run: all 126 emulators from the combined .rds (needs 48G).
#   N_EMS k>0 = SMOKE only: stream the first k per-target emulators from ems_sim{S}/
#     and subset the targets to match, so the end-to-end path (targets object, LHS
#     grid, chunked nth_implausible, truth decode + name guard, both output files)
#     can be exercised in ~1 GB on a login node. it does NOT exercise the 29 GB
#     combined load -- that must be smoked on a compute node before the real run.
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(hmer); library(lhs) })

# pin reticulate to the project conda env
# reticulate (>=1.41) will silently auto-provision an ephemeral uv-managed interpreter
# and install numpy into it when no python is pinned. that happens to satisfy np$load,
# which is why hmw_3 never tripped over it, but it is NOT cis_likelihood_emulation: it
# has no pandas and no simulator packages, so the truth decode below dies on it. pin
# the interpreter explicitly and verify before relying on it.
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
N_GRID <- if (length(args) >= 2) as.integer(args[2]) else 50000L
CHUNK <- if (length(args) >= 3) as.integer(args[3]) else 5000L
SMOKE <- if (length(args) >= 4) as.integer(args[4]) else 0L
N_EMS <- if (length(args) >= 5) as.integer(args[5]) else 0L
GATE <- if (length(args) >= 6) as.integer(args[6]) else 0L
SET <- if (length(args) >= 7) args[7] else "week"
stopifnot(SIM %in% c(74L, 58L, 2L), N_GRID > 0L, CHUNK > 0L, GATE %in% c(0L, 1L),
          SET %in% c("week", "month"))
# SET selects the aggregation arm. "week" (default) => byte-identical paths/behaviour to
# the certified weekly run. "month" => the parallel monthly namespace built by
# hmw_month_prep.py + hmw_3b_build_monthly.R (30 targets), for the weekly-vs-monthly
# NROY comparison. set_pfx is the filename infix ("" vs "month_"); N_targets_EXP is the
# expected target count the input-shape asserts check against.
set_pfx <- if (SET == "month") "month_" else ""
N_TARGETS_EXP <- if (SET == "month") 30L else 126L
if (N_EMS > 0L && SMOKE == 0L)
  stop("FATAL: N_EMS > 0 is a smoke-only reduction; pass SMOKE=1 to acknowledge it.")

OUT_DIR <- "results/hmer_weekly"
tag <- if (SMOKE == 1) "_smoke" else ""
# GATE=1 restricts the sweep to design-adequate targets (hmw_gate_targets.py). it is a
# different history-matching problem (fewer targets => a different NROY), so its outputs
# and its chunk cache carry a distinct "_gated" tag and can never be confused with, or
# reuse chunks from, an ungated run. see the gate-application block below.
gate_tag <- if (GATE == 1) "_gated" else ""
set_tag <- if (SET == "month") "_month" else ""
tag <- paste0(tag, gate_tag, set_tag)
CUTOFF <- 3      # locked
NTH <- 1L     # locked: nth_implausible n = 1 (max over the 126 targets)
GRID_SEED <- 1000L + SIM   # deterministic, per-sim, documented

cat(sprintf("=== hmw_5 NROY: sim=%d  n_grid=%d  chunk=%d  cutoff=%d  n=%d  smoke=%d ===\n",
            SIM, N_GRID, CHUNK, CUTOFF, NTH, SMOKE))

# inputs are always the production artefacts; only outputs carry the _smoke tag, so a
# smoke can never clobber a real result and never silently reads a stale smoke input.
tgt_path <- sprintf("%s/targets_%ssim%d.csv", OUT_DIR, set_pfx, SIM)
comb_path <- sprintf("%s/emulators_%swave1_sim%d.rds", OUT_DIR, set_pfx, SIM)
ems_dir <- sprintf("%s/ems_%ssim%d", OUT_DIR, set_pfx, SIM)
nroy_path <- sprintf("%s/nroy_wave1_sim%d%s.csv", OUT_DIR, SIM, tag)
chk_path <- sprintf("%s/nroy_truth_check_sim%d%s.csv", OUT_DIR, SIM, tag)
# the chunk cache is keyed on (n_grid, seed, n_ems) as well as sim: an LHS of a
# different size is a different design, not a prefix of the larger one, so reusing
# chunks across N_grid values would silently score the wrong points.
chunk_dir <- sprintf("%s/imp_chunks_sim%d_n%d_s%d%s%s", OUT_DIR, SIM, N_GRID,
                     1000L + SIM, if (N_EMS > 0L) sprintf("_e%d", N_EMS) else "", tag)
dir.create(chunk_dir, showWarnings = FALSE, recursive = TRUE)
if (!file.exists(tgt_path)) stop("FATAL: missing ", tgt_path)

# targets, direct from targets_sim{S}.csv
tg <- read.csv(tgt_path)
stopifnot(nrow(tg) == N_TARGETS_EXP, all(c("target", "val", "sigma_target") %in% names(tg)))
targets <- setNames(
  lapply(seq_len(nrow(tg)), function(i) list(val = tg$val[i], sigma = tg$sigma_target[i])),
  tg$target)
cat(sprintf("targets: %d from %s\n", length(targets), tgt_path))

# design-adequacy GATE (GATE=1)
# restrict tg + targets to the design-adequate set before the emulators are loaded, so
# the combined-load path can subset its 126-emulator list to match and the smoke path
# draws its N_EMS subset from the already-gated targets. see hmw_gate_targets.py for the
# rule and its justification. the gate list is read from disk (never recomputed here) so
# the sweep uses exactly the audited artefact.
dropped_targets <- character(0)
if (GATE == 1) {
  gate_path <- sprintf("%s/gate_targets_%ssim%d.csv", OUT_DIR, set_pfx, SIM)
  if (!file.exists(gate_path))
    stop("FATAL: GATE=1 but missing ", gate_path, " — run hmw_gate_targets.py first.")
  gt <- read.csv(gate_path)
  stopifnot(nrow(gt) == N_TARGETS_EXP, all(c("target", "adequate") %in% names(gt)),
            setequal(gt$target, tg$target))
  keep_g <- gt$target[as.logical(gt$adequate)]
  dropped_targets <- setdiff(tg$target, keep_g)
  tg <- tg[tg$target %in% keep_g, , drop = FALSE]
  targets <- targets[tg$target]
  cat(sprintf("GATE=1: design-adequacy gate from %s\n", gate_path))
  cat(sprintf("  kept %d/126 targets; dropped %d (obs above every training run)\n",
              nrow(tg), length(dropped_targets)))
  if (length(dropped_targets))
    cat(sprintf("  dropped: %s\n", paste(dropped_targets, collapse = ", ")))
} else {
  cat("GATE=0: all 126 targets swept (ungated — the reference/original run)\n")
}

# emulators
t_load <- Sys.time()
if (N_EMS > 0L) {
  keep <- tg$target[seq_len(min(N_EMS, nrow(tg)))]
  ems <- setNames(lapply(keep, function(t)
            readRDS(file.path(ems_dir, sprintf("em_%s.rds", t)))), keep)
  tg <- tg[match(keep, tg$target), ]
  targets <- targets[keep]
  cat(sprintf("  *** SMOKE: streamed %d/126 per-target emulators; targets subset to match.\n",
              length(ems)))
  cat("      NROY/truth numbers below are NOT the real result (126 targets are).\n")
} else {
  if (!file.exists(comb_path)) stop("FATAL: missing ", comb_path)
  cat(sprintf("loading %s ...\n", comb_path))
  ems <- readRDS(comb_path)
  if (GATE == 1) {                       # subset the 126-emulator list to the gated set
    stopifnot(all(tg$target %in% names(ems)))
    ems <- ems[tg$target]
    cat(sprintf("  GATE=1: subset combined emulators to %d gated targets\n", length(ems)))
  }
}
cat(sprintf("  %d emulators loaded in %.1f min\n", length(ems),
            as.numeric(difftime(Sys.time(), t_load, units = "mins"))))
stopifnot(length(ems) == nrow(tg), setequal(names(ems), tg$target))

# ranges: authoritative, from the emulators themselves
ranges <- ems[[1]]$ranges
pnames <- names(ranges)
stopifnot(length(ranges) == 31L)
# every emulator must agree on the box, else the sweep is incoherent
for (e in ems) stopifnot(identical(names(e$ranges), pnames),
                         isTRUE(all.equal(unname(unlist(e$ranges)), unname(unlist(ranges)))))
cat(sprintf("ranges: 31 params, identical across all %d emulators\n", length(ems)))

# 50,000-point space-filling grid over that box
# LHS rather than independent runif (the precedent's choice): same cost, strictly
# better coverage of a 31-d box at fixed N, which matters when the NROY fraction is
# small and we are counting survivors.
set.seed(GRID_SEED)
lo <- vapply(ranges, `[`, numeric(1), 1)
hi <- vapply(ranges, `[`, numeric(1), 2)
u <- randomLHS(N_GRID, length(ranges))
grid <- as.data.frame(sweep(sweep(u, 2, hi - lo, `*`), 2, lo, `+`))
names(grid) <- pnames
cat(sprintf("grid: %d x %d, LHS seed=%d, scaled to emulator ranges\n",
            nrow(grid), ncol(grid), GRID_SEED))

# chunked implausibility
starts <- seq(1L, N_GRID, by = CHUNK)
cat(sprintf("sweeping %d chunks of <=%d points...\n", length(starts), CHUNK))
t0 <- Sys.time()
imp <- numeric(N_GRID)
for (ci in seq_along(starts)) {
  i0 <- starts[ci]; i1 <- min(i0 + CHUNK - 1L, N_GRID)
  cpath <- file.path(chunk_dir, sprintf("imp_%06d_%06d.rds", i0, i1))
  if (file.exists(cpath)) {
    imp[i0:i1] <- readRDS(cpath)
    next
  }
  v <- nth_implausible(ems, grid[i0:i1, , drop = FALSE], targets, n = NTH)
  v <- as.numeric(v)
  stopifnot(length(v) == i1 - i0 + 1L)
  tmp <- paste0(cpath, ".tmp"); saveRDS(v, tmp); file.rename(tmp, cpath)
  imp[i0:i1] <- v
  el <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
  cat(sprintf("  chunk %d/%d [%d-%d]  min_I=%.3f  frac<=%d: %.4f  (%.1f min elapsed, ~%.1f min left)\n",
              ci, length(starts), i0, i1, min(v), CUTOFF, mean(v <= CUTOFF), el,
              el / ci * (length(starts) - ci)))
}
cat(sprintf("sweep done in %.1f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))

# NROY
nroy_mask <- imp <= CUTOFF
nroy <- grid[nroy_mask, , drop = FALSE]
nroy_frac <- mean(nroy_mask)
cat(sprintf("\nNROY: %d / %d (%.4f%%)  at I <= %d\n",
            nrow(nroy), N_GRID, 100 * nroy_frac, CUTOFF))
cat("implausibility distribution over the grid:\n"); print(summary(imp))
write.csv(nroy, nroy_path, row.names = FALSE)
cat(sprintf("wrote %s\n", nroy_path))

# TRUE THETA
# decoded with the SIMULATOR'S own decoder, not a hand-written key concatenation:
# param_value_dict_to_array() and get_param_names() both iterate the same
# _model_params ordering and skip zero-length entries (dL, dI here), so the values and
# the names cannot drift apart. This is the same routine the upstream
# posterior_as_csv.py uses to build true_vals.csv, and it indexes sim_params.json by
# list position == sim number.
cat("\n--- true-theta containment check ---\n")
cat(sprintf("  python: %s\n", reticulate::py_config()$python))
for (m in c("numpy", "pandas"))
  if (!reticulate::py_module_available(m))
    stop("FATAL: reticulate python has no '", m, "' — it is not the project env.\n",
         "  bound to: ", reticulate::py_config()$python)
reticulate::py_run_string(sprintf('
import sys, json, warnings
warnings.filterwarnings("ignore")
for p in ("CIS-seir/sim_study_EoE_fixed", "CIS-seir"):
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, pandas as pd
from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS, N_DAYS, N_STRATA
_d = pd.read_csv("data/sim_output.csv", dtype={"age": "string"},
                 parse_dates=["date"], index_col=0)
_ds = _d[_d["sim"] == %d]
_lp = PROBABILISTIC_MODEL_CLASS(model,
        _ds["obs_positives"].to_numpy().reshape((N_DAYS, N_STRATA)),
        _ds["num_tests"].to_numpy().reshape((N_DAYS, N_STRATA)), PRIORS)
truth_names = list(_lp.get_param_names())
truth_vals = [float(x) for x in _lp.param_value_dict_to_array(json.load(open("data/sim_params.json"))[%d])]
', SIM, SIM))
truth_names <- reticulate::py$truth_names
truth_vals <- as.numeric(reticulate::py$truth_vals)
stopifnot(length(truth_vals) == 31L, length(truth_names) == 31L)

# the guard: the decoder's names, once R-mangled, must be exactly the emulator input
# names in the same order. if this fails we would be scoring the truth at permuted
# coordinates and getting a confident, meaningless answer -- so refuse.
if (!identical(make.names(truth_names), pnames))
  stop("FATAL: true-theta parameter names do not match emulator inputs.\n",
       "  decoder: ", paste(head(make.names(truth_names), 4), collapse = ","), " ...\n",
       "  emulator: ", paste(head(pnames, 4), collapse = ","), " ...\n",
       "  REFUSING to score the truth at possibly-permuted coordinates.")
cat("  name/order guard: decoder names == emulator input names (31/31) OK\n")

truth_df <- as.data.frame(setNames(as.list(truth_vals), pnames))

# bounds guard
# independent cross-check that the box carried by the emulators really is the
# training-pool box: recompute the per-column min/max straight from
# wkprev_sim{S}_params.csv (what hmw_3 line 38 derived `ranges` from) and require
# agreement. if these ever diverge, `ranges` has drifted from the data.
poolP <- read.csv(sprintf("%s/wkprev_sim%d_params.csv", OUT_DIR, SIM))
stopifnot(identical(names(poolP), pnames), ncol(poolP) == 31L)
pool_lo <- vapply(poolP, min, numeric(1)); pool_hi <- vapply(poolP, max, numeric(1))
if (!isTRUE(all.equal(unname(pool_lo), unname(lo), tolerance = 1e-12)) ||
    !isTRUE(all.equal(unname(pool_hi), unname(hi), tolerance = 1e-12)))
  stop("FATAL: emulator ranges disagree with the training-pool min/max.")
cat("  bounds cross-check: em$ranges == wkprev_sim*_params.csv column min/max OK\n")

# print the constructed truth vector against the per-column bounds, every row, so a
# mis-mapped or wrongly-transformed coordinate is visible rather than inferred.
box_frac <- (truth_vals - lo) / (hi - lo)
out_of_box <- which(box_frac < 0 | box_frac > 1)
in_box <- length(out_of_box) == 0L
# how far outside, as a fraction of box width (0 when inside).
overshoot <- pmax(0, pmax(-box_frac, box_frac - 1))
# A genuine truth can sit marginally outside a finite LHS design box (sim 2's pi[4]
# does, by ~2%). A MIS-MAPPED or UN-TRANSFORMED coordinate misses by orders of
# magnitude. separate the two: warn on marginal, refuse on gross.
GROSS <- 0.10
cat(sprintf("\n  truth vector vs training bounds (%d params):\n", length(truth_vals)))
cat(sprintf("  %-3s %-18s %14s  %14s %14s  %8s %s\n",
            "idx", "param", "truth", "box_lo", "box_hi", "box_frac", "status"))
for (i in seq_along(truth_vals))
  cat(sprintf("  %-3d %-18s %14.6f  %14.6f %14.6f  %8.4f %s\n",
              i - 1L, pnames[i], truth_vals[i], lo[i], hi[i], box_frac[i],
              if (overshoot[i] > GROSS) "GROSS-OUT" else
              if (overshoot[i] > 0)     "outside"   else "in"))

if (any(overshoot > GROSS)) {
  bad <- which(overshoot > GROSS)
  stop("FATAL: ", length(bad), " truth coordinate(s) lie more than ",
       100 * GROSS, "% of the box width outside the training range:\n",
       paste(sprintf("    %s: truth=%.6g  box=[%.6g, %.6g]  outside by %.1f%% of width",
                     pnames[bad], truth_vals[bad], lo[bad], hi[bad],
                     100 * overshoot[bad]), collapse = "\n"),
       "\n  A miss of this size is a MIS-MAPPED or WRONGLY-TRANSFORMED coordinate,",
       "\n  not a truth that merely sits near the edge of a finite design.",
       "\n  REFUSING to compute implausibility on this vector.")
}
if (!in_box) {
  cat(sprintf("\n  *** WARNING: truth is marginally OUTSIDE the training box in %d/%d params:\n",
              length(out_of_box), length(truth_vals)))
  for (i in out_of_box)
    cat(sprintf("      %-18s truth=%.6f  box=[%.6f, %.6f]  overshoot=%.3f%% of width\n",
                pnames[i], truth_vals[i], lo[i], hi[i], 100 * overshoot[i]))
  cat("      => the truth implausibility below is an EXTRAPOLATION, and no grid point\n",
      "         drawn from this box can coincide with the truth. Interpret with care.\n")
} else cat("\n  truth is inside the training box in all 31 params\n")

truth_imp <- as.numeric(nth_implausible(ems, truth_df, targets, n = NTH))
# get_raw = TRUE returns a 1-row data.frame whose columns are sorted ascending by
# implausibility -- NOT in names(ems) order. the colnames carry the correct target
# names, so they must be read off the frame; assigning names(ems) positionally
# silently mis-attributes every value (caught in the smoke: it blamed the wrong
# weekly target for an otherwise-correct maximum).
raw_df <- nth_implausible(ems, truth_df, targets, n = NTH, get_raw = TRUE)
raw_imp <- setNames(as.numeric(raw_df[1, ]), colnames(raw_df))
stopifnot(setequal(names(raw_imp), names(ems)))
# self-check: n = 1 makes nth_implausible the max over targets, so the two paths agree
if (!isTRUE(all.equal(max(raw_imp), truth_imp)))
  stop(sprintf("FATAL: max(per-target raw)=%.6f != nth_implausible(n=1)=%.6f",
               max(raw_imp), truth_imp))
ord <- order(-raw_imp)

cat(sprintf("\n  truth implausibility (n=%d) = %.4f    cutoff = %d    => %s\n",
            NTH, truth_imp, CUTOFF,
            if (truth_imp <= CUTOFF) "TRUTH IS INSIDE NROY" else "TRUTH IS EXCLUDED"))
cat("  worst 5 targets at the truth:\n")
for (i in head(ord, 5))
  cat(sprintf("    %-14s I=%.3f  (val=%.5f, sigma=%.5f)\n",
              names(raw_imp)[i], raw_imp[i],
              tg$val[match(names(raw_imp)[i], tg$target)],
              tg$sigma_target[match(names(raw_imp)[i], tg$target)]))
cat(sprintf("  per-target implausibility at truth: median=%.3f  n>%d: %d/%d\n",
            median(raw_imp), CUTOFF, sum(raw_imp > CUTOFF), length(raw_imp)))
# n = 1 makes nth_implausible a max over targets, so adding targets can only raise it:
# a truth already above the cutoff on a subset is excluded on the full set too.
if (N_EMS > 0L && truth_imp > CUTOFF)
  cat(sprintf(paste0("  NB: n=1 is a max over targets, so the full 126-target truth\n",
                     "      implausibility is >= %.4f. This exclusion CANNOT be undone\n",
                     "      by the remaining %d targets.\n"),
              truth_imp, 126L - length(raw_imp)))

write.csv(data.frame(
  sim = SIM, n_grid = N_GRID, cutoff = CUTOFF, nth = NTH,
  gate = GATE, n_targets = length(targets),
  n_targets_dropped = length(dropped_targets),
  dropped_targets = paste(dropped_targets, collapse = ";"),
  n_nroy = nrow(nroy), nroy_frac = nroy_frac,
  truth_implausibility = truth_imp,
  truth_in_nroy = truth_imp <= CUTOFF,
  truth_in_prior_box = in_box,
  n_params_out_of_box = length(out_of_box),
  params_out_of_box = paste(pnames[out_of_box], collapse = ";"),
  worst_target = names(raw_imp)[ord[1]],
  worst_target_imp = raw_imp[ord[1]],
  n_targets_over_cutoff_at_truth = sum(raw_imp > CUTOFF),
  median_target_imp_at_truth = median(raw_imp),
  grid_seed = GRID_SEED,
  stringsAsFactors = FALSE), chk_path, row.names = FALSE)
cat(sprintf("\nwrote %s\n", chk_path))

if (SMOKE == 0 && N_GRID >= 50000L)
  writeLines("done", sprintf("HMW5_DONE_sim%d.txt", SIM))
