#!/usr/bin/env Rscript
# figure-1 grid reconstruction: regenerate the wave-1 50,000-point NROY grid identically to
# hmw_5_nroy.R (set.seed(1000+SIM); randomLHS(50000,31) scaled to the wave-1 emulator ranges
# em$ranges) and attach the per-point max implausibility read from the stored gated chunks
# (imp_chunks_sim{S}_n50000_s{1000+S}_gated/). writes <scratch>/grid_sim{S}.csv (31 params + imp)
# for the Python plotter, and asserts the reconstruction matches the stored NROY count/fraction.
# loads one ~66 MB per-target emulator for its ranges only (not the 8.6 GB combined).
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(hmer); library(lhs) })
args <- commandArgs(trailingOnly = TRUE)
SCRATCH <- args[1]
OUT <- "results/hmer_weekly"; N_GRID <- 50000L; CHUNK <- 5000L; CUTOFF <- 3
for (SIM in c(74L, 58L, 2L)) {
  GRID_SEED <- 1000L + SIM
  em <- readRDS(sprintf("%s/ems_sim%d/em_prev_w00_s0.rds", OUT, SIM))
  ranges <- em$ranges; pnames <- names(ranges); rm(em)
  lo <- vapply(ranges, `[`, numeric(1), 1); hi <- vapply(ranges, `[`, numeric(1), 2)
  set.seed(GRID_SEED)
  u <- randomLHS(N_GRID, length(ranges))
  grid <- sweep(sweep(u, 2, hi - lo, `*`), 2, lo, `+`); colnames(grid) <- pnames
  # imp from the 10 gated chunks
  cdir <- sprintf("%s/imp_chunks_sim%d_n%d_s%d_gated", OUT, SIM, N_GRID, GRID_SEED)
  starts <- seq(1L, N_GRID, by = CHUNK); imp <- numeric(N_GRID)
  for (i0 in starts) { i1 <- min(i0 + CHUNK - 1L, N_GRID)
    imp[i0:i1] <- readRDS(file.path(cdir, sprintf("imp_%06d_%06d.rds", i0, i1))) }
  # confirm reconstruction vs stored nroy_truth_check
  chk <- read.csv(sprintf("%s/nroy_truth_check_sim%d_gated.csv", OUT, SIM))
  n_recon <- sum(imp <= CUTOFF); f_recon <- mean(imp <= CUTOFF)
  cat(sprintf("sim%d: recon NROY=%d (%.5f)  stored n_nroy=%d nroy_frac=%.5f  MATCH=%s\n",
              SIM, n_recon, f_recon, chk$n_nroy, chk$nroy_frac,
              n_recon == chk$n_nroy && abs(f_recon - chk$nroy_frac) < 1e-9))
  # also: survivor bounding-box (for the param-constraint ranking cross-check)
  write.csv(cbind(as.data.frame(grid), imp = imp),
            sprintf("%s/grid_sim%d.csv", SCRATCH, SIM), row.names = FALSE)
  write.csv(data.frame(param = pnames, lo = lo, hi = hi),
            sprintf("%s/ranges_sim%d.csv", SCRATCH, SIM), row.names = FALSE)
}
cat("wrote grid_sim{74,58,2}.csv + ranges_sim{74,58,2}.csv to scratch\n")
