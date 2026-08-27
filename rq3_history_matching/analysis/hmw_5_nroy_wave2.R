#!/usr/bin/env Rscript
# layer-1 HM, step 5 (WAVE 2): two-WAVE INTERSECTION NROY + truth check.
#
# wave-2 copy of hmw_5_nroy.R. A grid point is in the wave-2 NROY iff it clears the cutoff
# under both waves:  max implausibility over the WAVE-1 emulators <= 3  and  max over the
# WAVE-2 emulators <= 3  (strict max, nth = 1, cutoff 3). same locked decisions as wave 1.
#
# grid (critical): the same 50,000-point grid as wave 1, regenerated identically from
# grid_seed = 1000 + SIM over the WAVE-1 emulators' ranges (the training box hmw_3 set from
# the full 10,000-row pool). the wave-2 emulators are trained on a design inside the wave-1
# NROY, so their ranges are far narrower; sampling over them would give a non-comparable grid
# and a meaningless fraction. we never use the wave-2 ranges for the grid -- only the wave-1
# box, so wave-1 and wave-2 fractions are on one ruler. hmer extrapolates silently on grid
# points outside a wave-2 emulator's training range (scale_input does not clip); its predictive
# variance inflates there, so such points get small implausibility and are not excluded by
# wave 2 -- the intended fail-safe (wave 2 refines only where it has information).
#
# gates differ per WAVE: wave-1 emulators are scored on gate_targets_sim{S}.csv (the wave-1
# gate), wave-2 emulators on gate_targets_wave2_sim{S}.csv (the wave-2 gate). each gate asks
# whether that wave's training design supports the target; they are not the same set (e.g.
# sim58: wave-1 drops none, wave-2 drops prev_w04_s4). the intersection uses each wave's own
# gated emulator set.
#
# WAVE-1 implausibility is REUSED (full run): the wave-1 gated per-chunk implausibility is on
# disk at imp_chunks_sim{S}_n{N}_s{1000+S}_gated/ (10 chunks). regenerating the identical
# seeded grid, we read those chunks and never load the 8.6 GB wave-1 combined. only the
# wave-2 combined (~29 GB resident) is loaded -> fits 48 G. if the cache is incomplete we fall
# back to loading emulators_wave1_sim{S}.rds and sweeping. the two combined artefacts are
# never resident at once.
#
# usage: Rscript hmw_5_nroy_wave2.R SIM [N_grid=50000] [CHUNK=5000] [SMOKE=0] [N_EMS=0]
#   N_EMS 0 = real run: wave-1 imp reused/loaded, wave-2 from emulators_wave2_sim{S}.rds (48G).
#   N_EMS k>0 = SMOKE only (login-node safe, ~1 GB): stream the first k WAVE-1 per-target
#     emulators from ems_sim{S}/ and use them in both slots as a stand-in for the (not-yet-
#     built) wave-2 combined. the intersection of wave 1 with itself must reproduce the wave-1
#     NROY on the subset -- a genuine correctness test of the combine logic. it does not exercise
#     two different emulator sets, the differing gates, or wave-2 out-of-design extrapolation;
#     those need the wave-2 combined and a compute node.
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(hmer); library(lhs) })

bind_project_python <- function() {
  if (nzchar(Sys.getenv("RETICULATE_PYTHON"))) return(invisible(NULL))
  cp <- Sys.getenv("CONDA_PREFIX")
  if (!nzchar(cp))
    stop("FATAL: CONDA_PREFIX unset -- `conda activate cis_likelihood_emulation` first.")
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
stopifnot(SIM %in% c(74L, 58L, 2L), N_GRID > 0L, CHUNK > 0L)
if (N_EMS > 0L && SMOKE == 0L)
  stop("FATAL: N_EMS > 0 is a smoke-only reduction; pass SMOKE=1 to acknowledge it.")

OUT_DIR <- "results/hmer_weekly"
tag <- paste0(if (SMOKE == 1) "_smoke" else "", "_gated")
CUTOFF <- 3
NTH <- 1L
GRID_SEED <- 1000L + SIM
N_TARGETS_EXP <- 126L
cat(sprintf("=== hmw_5 WAVE-2 intersection: sim=%d  n_grid=%d  chunk=%d  cutoff=%d  smoke=%d ===\n",
            SIM, N_GRID, CHUNK, CUTOFF, SMOKE))

tgt_path <- sprintf("%s/targets_sim%d.csv", OUT_DIR, SIM)
if (!file.exists(tgt_path)) stop("FATAL: missing ", tgt_path)
tg_all <- read.csv(tgt_path)
stopifnot(nrow(tg_all) == N_TARGETS_EXP, all(c("target","val","sigma_target") %in% names(tg_all)))
mk_targets <- function(tg) setNames(
  lapply(seq_len(nrow(tg)), function(i) list(val = tg$val[i], sigma = tg$sigma_target[i])), tg$target)

gated_targets <- function(wave) {
  gp <- if (wave == 1) sprintf("%s/gate_targets_sim%d.csv", OUT_DIR, SIM)
        else           sprintf("%s/gate_targets_wave2_sim%d.csv", OUT_DIR, SIM)
  if (!file.exists(gp)) stop("FATAL: missing gate ", gp)
  gt <- read.csv(gp)
  stopifnot(nrow(gt) == N_TARGETS_EXP, all(c("target","adequate") %in% names(gt)),
            setequal(gt$target, tg_all$target))
  keep <- gt$target[as.logical(gt$adequate)]
  list(keep = keep, dropped = setdiff(tg_all$target, keep), path = gp)
}
g1 <- gated_targets(1); g2 <- gated_targets(2)
cat(sprintf("gate wave1: %d kept, dropped {%s}\n", length(g1$keep), paste(g1$dropped, collapse=",")))
cat(sprintf("gate wave2: %d kept, dropped {%s}\n", length(g2$keep), paste(g2$dropped, collapse=",")))

r_em <- readRDS(sprintf("%s/ems_sim%d/em_%s.rds", OUT_DIR, SIM, tg_all$target[1]))
ranges <- r_em$ranges; pnames <- names(ranges); rm(r_em); stopifnot(length(ranges) == 31L)
lo <- vapply(ranges, `[`, numeric(1), 1); hi <- vapply(ranges, `[`, numeric(1), 2)
poolP <- read.csv(sprintf("%s/wkprev_sim%d_params.csv", OUT_DIR, SIM))
stopifnot(identical(names(poolP), pnames), ncol(poolP) == 31L)
if (!isTRUE(all.equal(unname(vapply(poolP, min, numeric(1))), unname(lo), tolerance = 1e-12)) ||
    !isTRUE(all.equal(unname(vapply(poolP, max, numeric(1))), unname(hi), tolerance = 1e-12)))
  stop("FATAL: emulator ranges disagree with training-pool min/max.")
set.seed(GRID_SEED)
u <- randomLHS(N_GRID, length(ranges))
grid <- as.data.frame(sweep(sweep(u, 2, hi - lo, `*`), 2, lo, `+`)); names(grid) <- pnames
cat(sprintf("grid: %d x 31, LHS seed=%d, WAVE-1 ranges (bounds cross-check OK)\n", nrow(grid), GRID_SEED))

score_wave <- function(wave, keep, targets) {
  chunk_dir <- sprintf("%s/imp_chunks_sim%d_n%d_s%d%s_w%d", OUT_DIR, SIM, N_GRID, GRID_SEED,
                       if (N_EMS > 0L) sprintf("_e%d", N_EMS) else "", wave)
  reuse_dir <- sprintf("%s/imp_chunks_sim%d_n%d_s%d_gated", OUT_DIR, SIM, N_GRID, GRID_SEED)
  starts <- seq(1L, N_GRID, by = CHUNK)
  if (wave == 1 && N_EMS == 0L && dir.exists(reuse_dir) &&
      length(list.files(reuse_dir, "^imp_.*\\.rds$")) == length(starts)) {
    imp <- numeric(N_GRID)
    for (ci in seq_along(starts)) {
      i0 <- starts[ci]; i1 <- min(i0 + CHUNK - 1L, N_GRID)
      imp[i0:i1] <- readRDS(file.path(reuse_dir, sprintf("imp_%06d_%06d.rds", i0, i1)))
    }
    cat(sprintf("  wave1: REUSED %d cached gated chunks from %s (no emulator load)\n",
                length(starts), reuse_dir))
    return(imp)
  }
  dir.create(chunk_dir, showWarnings = FALSE, recursive = TRUE)
  if (N_EMS > 0L) {
    ss <- keep[seq_len(min(N_EMS, length(keep)))]
    ems <- setNames(lapply(ss, function(t) readRDS(sprintf("%s/ems_sim%d/em_%s.rds", OUT_DIR, SIM, t))), ss)
    targets <- targets[ss]
    cat(sprintf("  wave%d SMOKE: streamed %d wave-1 per-target emulators (stand-in)\n", wave, length(ems)))
  } else {
    comb <- if (wave == 1) sprintf("%s/emulators_wave1_sim%d.rds", OUT_DIR, SIM)
            else           sprintf("%s/emulators_wave2_sim%d.rds", OUT_DIR, SIM)
    if (!file.exists(comb)) stop("FATAL: missing ", comb,
        if (wave == 2) " -- the wave-2 build must be COMPLETE before the sweep." else "")
    cat(sprintf("  wave%d: loading %s ...\n", wave, comb)); ems <- readRDS(comb)
    stopifnot(all(keep %in% names(ems))); ems <- ems[keep]
  }
  stopifnot(setequal(names(ems), names(targets)))
  imp <- numeric(N_GRID)
  for (ci in seq_along(starts)) {
    i0 <- starts[ci]; i1 <- min(i0 + CHUNK - 1L, N_GRID)
    cpath <- file.path(chunk_dir, sprintf("imp_%06d_%06d.rds", i0, i1))
    if (file.exists(cpath)) { imp[i0:i1] <- readRDS(cpath); next }
    v <- as.numeric(nth_implausible(ems, grid[i0:i1, , drop = FALSE], targets, n = NTH))
    stopifnot(length(v) == i1 - i0 + 1L)
    tmp <- paste0(cpath, ".tmp"); saveRDS(v, tmp); file.rename(tmp, cpath); imp[i0:i1] <- v
  }
  attr(imp, "ems") <- ems
  imp
}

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
truth_names <- reticulate::py$truth_names; truth_vals <- as.numeric(reticulate::py$truth_vals)
stopifnot(length(truth_vals) == 31L)
if (!identical(make.names(truth_names), pnames))
  stop("FATAL: true-theta names != emulator inputs -- refusing to score at permuted coordinates.")
truth_df <- as.data.frame(setNames(as.list(truth_vals), pnames))
box_frac <- (truth_vals - lo) / (hi - lo); in_box <- all(box_frac >= 0 & box_frac <= 1)

truth_max <- function(imp_obj, targets) {
  ems <- attr(imp_obj, "ems")
  if (!is.null(ems)) {
    tv <- as.numeric(nth_implausible(ems, truth_df, targets, n = NTH))
    raw <- nth_implausible(ems, truth_df, targets, n = NTH, get_raw = TRUE)
    ri <- setNames(as.numeric(raw[1, ]), colnames(raw))
    return(list(imp = tv, worst = names(ri)[which.max(ri)], worst_imp = max(ri), n_over = sum(ri > CUTOFF)))
  }
  chk <- read.csv(sprintf("%s/nroy_truth_check_sim%d_gated.csv", OUT_DIR, SIM))
  list(imp = chk$truth_implausibility[1], worst = chk$worst_target[1],
       worst_imp = chk$worst_target_imp[1], n_over = chk$n_targets_over_cutoff_at_truth[1])
}

imp1 <- score_wave(1, g1$keep, mk_targets(tg_all[tg_all$target %in% g1$keep, ]))
t1 <- truth_max(imp1, mk_targets(tg_all[tg_all$target %in% g1$keep, ]))
attr(imp1, "ems") <- NULL; gc(verbose = FALSE)
if (SMOKE == 1 && N_EMS > 0L) {
  imp2 <- imp1; t2 <- t1
  cat("  wave2 SMOKE: reusing wave-1 stand-in (imp2 := imp1) -- tests A intersect A = A\n")
} else {
  imp2 <- score_wave(2, g2$keep, mk_targets(tg_all[tg_all$target %in% g2$keep, ]))
  t2 <- truth_max(imp2, mk_targets(tg_all[tg_all$target %in% g2$keep, ]))
  attr(imp2, "ems") <- NULL; gc(verbose = FALSE)
}

m1 <- imp1 <= CUTOFF; m2 <- imp2 <= CUTOFF; inter <- m1 & m2
n1 <- sum(m1); n2 <- sum(m2); ni <- sum(inter)
cat(sprintf("\nwave1 NROY: %d/%d (%.4f%%)   wave2 NROY: %d/%d (%.4f%%)   INTERSECTION: %d/%d (%.4f%%)\n",
            n1, N_GRID, 100*n1/N_GRID, n2, N_GRID, 100*n2/N_GRID, ni, N_GRID, 100*ni/N_GRID))
cat(sprintf("  intersection as fraction of grid = %.4f%%   of wave-1 NROY = %.4f%%\n",
            100*ni/N_GRID, if (n1 > 0) 100*ni/n1 else NA_real_))

nroy_path <- sprintf("%s/nroy_wave2_sim%d%s.csv", OUT_DIR, SIM, tag)
perpt_path <- sprintf("%s/nroy_wave2_perpoint_sim%d%s.csv", OUT_DIR, SIM, tag)
chk_path <- sprintf("%s/nroy_truth_check_wave2_sim%d%s.csv", OUT_DIR, SIM, tag)
write.csv(grid[inter, , drop = FALSE], nroy_path, row.names = FALSE)
write.csv(data.frame(wave1_max = imp1, wave2_max = imp2, retained = inter), perpt_path, row.names = FALSE)
truth_ret <- (t1$imp <= CUTOFF) && (t2$imp <= CUTOFF)
cat(sprintf("\ntruth: wave1_max=%.4f (worst %s) wave2_max=%.4f (worst %s)  retained=%s\n",
            t1$imp, t1$worst, t2$imp, t2$worst, truth_ret))
write.csv(data.frame(
  sim = SIM, n_grid = N_GRID, cutoff = CUTOFF, nth = NTH,
  n_targets_wave1 = length(g1$keep), n_targets_wave2 = length(g2$keep),
  dropped_wave1 = paste(g1$dropped, collapse=";"), dropped_wave2 = paste(g2$dropped, collapse=";"),
  n_nroy_wave1 = n1, n_nroy_wave2 = n2, n_nroy_intersection = ni,
  frac_grid = ni / N_GRID, frac_of_wave1_nroy = if (n1 > 0) ni / n1 else NA_real_,
  truth_wave1_max = t1$imp, truth_wave2_max = t2$imp, truth_in_wave2_nroy = truth_ret,
  truth_in_box = in_box, worst_target_wave1 = t1$worst, worst_target_wave2 = t2$worst,
  n_over_at_truth_wave1 = t1$n_over, n_over_at_truth_wave2 = t2$n_over,
  grid_seed = GRID_SEED, stringsAsFactors = FALSE), chk_path, row.names = FALSE)
cat(sprintf("wrote %s\n  + %s\n  + %s\n", nroy_path, perpt_path, chk_path))
if (SMOKE == 0 && N_GRID >= 50000L) writeLines("done", sprintf("HMW5_WAVE2_DONE_sim%d.txt", SIM))
