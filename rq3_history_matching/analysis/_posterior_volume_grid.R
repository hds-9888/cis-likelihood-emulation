#!/usr/bin/env Rscript
# regenerate the exact 50,000-point NROY sweep grid for each sim, for the step-4
# sanity check of the posterior-volume analysis. reproduces hmw_5_nroy.R verbatim:
# the box is min/max of the wave-1 design (wkprev_sim{S}_params.csv, the same object
# the emulators store as $ranges), seed = 1000 + SIM, randomLHS scaled to the box.
# writes grid coordinates to the scratchpad only; touches nothing under results/.
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages(library(lhs))
OUTDIR <- Sys.getenv("PV_SCRATCH")
stopifnot(nzchar(OUTDIR))
N_GRID <- 50000L
for (SIM in c(74L, 58L, 2L)) {
  params <- read.csv(sprintf("results/hmer_weekly/wkprev_sim%d_params.csv", SIM))
  stopifnot(ncol(params) == 31L)
  lo <- vapply(params, min, numeric(1))
  hi <- vapply(params, max, numeric(1))
  set.seed(1000L + SIM)                       # grid_seed, exactly as hmw_5_nroy.R
  u <- randomLHS(N_GRID, length(lo))
  grid <- sweep(sweep(u, 2, hi - lo, `*`), 2, lo, `+`)
  colnames(grid) <- names(params)
  write.csv(grid, file.path(OUTDIR, sprintf("grid_sim%d.csv", SIM)), row.names = FALSE)
  cat(sprintf("sim%d grid: %d x %d, seed=%d\n", SIM, nrow(grid), ncol(grid), 1000L + SIM))
}
