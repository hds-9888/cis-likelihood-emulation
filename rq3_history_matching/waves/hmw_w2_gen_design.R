#!/usr/bin/env Rscript
# wave 2, step 1: generate the wave-2 training design by sampling the wave-1 NROY region.
#
# this is the one genuinely new piece of the wave-2 pipeline. everything downstream reuses
# the wave-1 machinery on a wave-2 pool: hmw_2 (simulator eval) -> hmw_gate_targets ->
# hmw_3 (build) -> hmw_5 (sweep, combining wave-1 and wave-2 implausibility).
#
# method: hmer's own generate_new_design(ems, n, targets, cutoff=3) — the field-standard
# wave proposal (LHS + line + importance sampling), NOT hand-rolled uniform rejection.
# uniform rejection would be hopeless here: the wave-1 gated NROY is 2.19% of the box, so
# ~460k candidates would be needed for 10k points; generate_new_design fills a small
# region efficiently. it returns points that pass the wave-1 gated emulators at I<=3, i.e.
# a fresh, denser sample of exactly the region wave 2 is meant to refine.
#
# which emulators define the region: the gated wave-1 set (109 targets for sim74) — the
# 2.19% NROY we are refining was produced by those, so the wave-2 design must be drawn
# w.r.t. the same 109. the 17 gate-dropped early-week targets are NOT used to constrain the
# design; whether they become usable again on the wave-2 pool is a separate question the
# downstream gate re-run answers (the wave-2 pool sits in the high-i0 posterior region, so
# it is expected to finally reach their observed prevalence — the motivating upside).
#
# why sim74 first (pilot): tight region, truth safely inside the box (I=2.912 < 3), and the
# gate-reinstatement upside. sim2 is deferred — its truth is ~2.4% outside the box, so a
# wave-2 design drawn from its NROY could refine toward excluding the truth.
#
# output: data/lhs_train_wave2_sim{S}_n{N}.csv, with the 31 CANONICAL param columns
# (pi[0]..theta, unmangled) that hmw_2 / the simulator consume — same format as the wave-1
# pool's first 31 columns, so hmw_2 reads it unchanged (given its --pool override).
#
# usage: Rscript hmw_w2_gen_design.R SIM [N_points=10000] [CUTOFF=3] [SEED=<SIM>2] [SMOKE_NEMS=0]
#   SMOKE_NEMS k>0 = smoke: use only the first k gated emulators + a small n, to exercise
#     the generate_new_design call path on a login node (NOT the real region).
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages(library(hmer))

args <- commandArgs(trailingOnly = TRUE)
SIM <- as.integer(args[1])
N_PTS <- if (length(args) >= 2) as.integer(args[2]) else 10000L
CUTOFF <- if (length(args) >= 3) as.integer(args[3]) else 3L
SEED <- if (length(args) >= 4) as.integer(args[4]) else as.integer(paste0(SIM, "2"))
SMOKE_NEMS <- if (length(args) >= 5) as.integer(args[5]) else 0L
stopifnot(SIM %in% c(74L, 58L, 2L), N_PTS > 0L, CUTOFF > 0L)

OUT_DIR <- "results/hmer_weekly"
CANONICAL <- c(sprintf("pi[%d]", 0:5), "i0", "matrix_modifiers", "psir",
               sprintf("beta[%d]", 0:20), "theta")            # simulator's param order
stopifnot(length(CANONICAL) == 31L)

cat(sprintf("=== hmw_w2 design gen: sim=%d  n_points=%d  cutoff=%d  seed=%d  smoke_nems=%d ===\n",
            SIM, N_PTS, CUTOFF, SEED, SMOKE_NEMS))

# gated targets (the region-defining set)
tgt_path <- sprintf("%s/targets_sim%d.csv", OUT_DIR, SIM)
gate_path <- sprintf("%s/gate_targets_sim%d.csv", OUT_DIR, SIM)
ems_dir <- sprintf("%s/ems_sim%d", OUT_DIR, SIM)
comb_path <- sprintf("%s/emulators_wave1_sim%d.rds", OUT_DIR, SIM)
for (p in c(tgt_path, gate_path)) if (!file.exists(p)) stop("FATAL: missing ", p)

tg <- read.csv(tgt_path)
gt <- read.csv(gate_path)
stopifnot(nrow(tg) == 126L, nrow(gt) == 126L, setequal(gt$target, tg$target))
keep <- gt$target[as.logical(gt$adequate)]
tg <- tg[tg$target %in% keep, , drop = FALSE]
cat(sprintf("gated targets: %d/126 (dropped %d)\n", nrow(tg), 126L - nrow(tg)))

targets <- setNames(
  lapply(seq_len(nrow(tg)), function(i) list(val = tg$val[i], sigma = tg$sigma_target[i])),
  tg$target)

# emulators (gated set)
if (SMOKE_NEMS > 0L) {
  use <- head(tg$target, SMOKE_NEMS)
  ems <- setNames(lapply(use, function(t)
           readRDS(file.path(ems_dir, sprintf("em_%s.rds", t)))), use)
  targets <- targets[use]
  cat(sprintf("*** SMOKE: %d streamed emulators; design is NOT the real region.\n", length(ems)))
} else {
  if (!file.exists(comb_path)) stop("FATAL: missing ", comb_path, " (need the 48G combined load)")
  cat(sprintf("loading %s (needs ~29 GB resident)...\n", comb_path))
  ems_all <- readRDS(comb_path)
  ems <- ems_all[keep]                          # subset to the 109 gated emulators
  stopifnot(length(ems) == length(keep), !any(vapply(ems, is.null, logical(1))))
  cat(sprintf("  loaded + subset to %d gated emulators\n", length(ems)))
}
pnames <- names(ems[[1]]$ranges)                # mangled, canonical order
stopifnot(length(pnames) == 31L)

# plausible_set: seed generation from the wave-1 strict-max NROY survivors
# the 1093 wave-1 gated NROY points (nroy_wave1_sim{S}_gated.csv) are known strict-max
# (nth=1) non-implausible points at this cutoff. passing them lets generate_new_design
# skip the slow full-box LHS proposal and sample around known-good points (line +
# importance), and anchors generation to exactly the region wave 1 defined. their column
# names already match the emulator inputs (mangled, same order) — asserted.
pset <- read.csv(sprintf("%s/nroy_wave1_sim%d_gated.csv", OUT_DIR, SIM), check.names = FALSE)
stopifnot(ncol(pset) == 31L, identical(colnames(pset), pnames))
cat(sprintf("plausible_set: %d wave-1 strict-max NROY survivors\n", nrow(pset)))

# generate the wave-2 design
set.seed(SEED)
t0 <- Sys.time()
cat(sprintf("generate_new_design: %d points from the wave-1 NROY (cutoff %d, STRICT max)...\n",
            N_PTS, CUTOFF))
# opts=list(nth=1): use STRICT-max implausibility, matching the wave-1 NROY definition
# (hmw_5 NTH=1L). hmer defaults to second-max for >10 emulators, which refines a looser
# region than wave 1 — that mismatch is what made run 32040566 re-score at only 76.6%
# strict-max (the returned points allowed one target to exceed the cutoff).
design <- generate_new_design(ems, N_PTS, targets, cutoff = CUTOFF,
                              plausible_set = pset, opts = list(nth = 1), verbose = TRUE)
cat(sprintf("  returned %d points in %.1f min\n", nrow(design),
            as.numeric(difftime(Sys.time(), t0, units = "mins"))))
stopifnot(ncol(design) == 31L, identical(names(design), pnames))

# write first — never let a post-hoc check discard the expensive result
# run 32040566 completed generate_new_design (10.9 h) then threw the design away when the
# re-score guard raised before writing. write now (tmp+rename), then score, so a surprising
# re-score fraction is a warning to inspect, not 10+ lost hours. `design` keeps its mangled
# names for scoring; the CSV gets canonical names via a copy.
out <- if (SMOKE_NEMS > 0L) {
  sprintf("data/lhs_train_wave2_sim%d_n%d_SMOKE.csv", SIM, N_PTS)
} else {
  sprintf("data/lhs_train_wave2_sim%d_n%d.csv", SIM, N_PTS)
}
out_df <- design; colnames(out_df) <- CANONICAL   # positional: em ranges order == canonical
tmp <- paste0(out, ".tmp"); write.csv(out_df, tmp, row.names = FALSE); invisible(file.rename(tmp, out))
cat(sprintf("wrote %s  (%d x 31, canonical param names)\n", out, nrow(design)))

# re-score after writing: report the strict-max in-NROY fraction (never discard)
imp <- nth_implausible(ems, design, targets, n = 1L)
frac_ok <- mean(as.numeric(imp) <= CUTOFF)
cat(sprintf(paste0("  re-score check: %.1f%% of the design has STRICT-max implausibility",
                   " <= %d (expect ~100%% now that nth=1 is enforced)\n"), 100 * frac_ok, CUTOFF))
if (frac_ok < 0.90 && SMOKE_NEMS == 0L)
  cat("  *** WARNING: <90% strict-max in NROY — inspect the design before running the",
      "simulator on it; the CSV is written regardless. ***\n")

# report the region: how much each parameter is constrained vs the box
lo <- vapply(ems[[1]]$ranges, `[`, numeric(1), 1)
hi <- vapply(ems[[1]]$ranges, `[`, numeric(1), 2)
box_w <- hi - lo
dsg_w <- apply(design, 2, function(x) diff(range(x)))
frac <- dsg_w / box_w
cat("\n  wave-2 design span as a fraction of the prior-box width (most constrained first):\n")
ord <- order(frac)
for (i in head(ord, 8))
  cat(sprintf("    %-18s %.3f of box   [%.4g, %.4g]\n",
              CANONICAL[i], frac[i], min(design[[i]]), max(design[[i]])))
if (SMOKE_NEMS == 0L) writeLines("done", sprintf("HMW_W2_DESIGN_DONE_sim%d.txt", SIM))
