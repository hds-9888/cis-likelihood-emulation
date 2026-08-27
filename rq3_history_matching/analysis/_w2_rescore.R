#!/usr/bin/env Rscript
# step 2 (wave-2 verification): independent strict-max NROY re-score of the wave-2
# design against the wave-1 emulators, using the gated target set (125 for sim74, 126
# otherwise). does not trust the generator's own re-score claim.
#
# streams per-target emulators ems_sim{S}/em_*.rds one at A time (~66 MB resident) — the
# same objects the combined 8.6 GB file was assembled from — so this runs low-RAM on a
# login node. implausibility I(x) = |z - E[f(x)]| / sqrt(var[f(x)] + sigma_target^2)
# (disc = 0), via em$implausibility (hmer's own). strict max over active targets (nth=1).
#
# writes results/version_switch/w2_rescore_sim{S}.csv: per design point, max_imp + argmax
# target; and prints the summary (fraction <=3, distribution, top-10 argmax targets).
# read-only w.r.t. wave-1 artefacts. usage: Rscript _w2_rescore.R SIM
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages(library(hmer))

args <- commandArgs(trailingOnly = TRUE)
SIM <- as.integer(args[1]); stopifnot(SIM %in% c(74L,58L,2L))
HM <- "results/hmer_weekly"; OUT <- "results/version_switch"; CUTOFF <- 3

tg <- read.csv(sprintf("%s/targets_sim%d.csv", HM, SIM))
gate <- read.csv(sprintf("%s/gate_targets_sim%d.csv", HM, SIM))
stopifnot(nrow(tg)==126L, nrow(gate)==126L)
active <- gate$target[as.logical(gate$adequate)]          # gated set (125 / 126)
cat(sprintf("sim%d: %d active (gated) targets of 126\n", SIM, length(active)))

des <- read.csv(sprintf("data/lhs_train_wave2_sim%d_n10000.csv", SIM), check.names=FALSE)
# emulators index inputs by hmer's mangled names (pi.0.); read.csv here keeps brackets,
# so rename design columns to the emulator range names (order is canonical + identical).
em1 <- readRDS(sprintf("%s/ems_sim%d/em_%s.rds", HM, SIM, active[1]))
rn <- names(em1$ranges); stopifnot(ncol(des)==length(rn))
colnames(des) <- rn
cat(sprintf("  design %d x %d; scoring against %d emulators (streamed)\n",
            nrow(des), ncol(des), length(active)))

N <- nrow(des)
max_imp <- rep(-Inf, N); argmax <- rep(NA_character_, N)
t0 <- Sys.time()
for (k in seq_along(active)) {
  tname <- active[k]
  em <- if (k==1) em1 else readRDS(sprintf("%s/ems_sim%d/em_%s.rds", HM, SIM, tname))
  z <- list(val = tg$val[match(tname, tg$target)], sigma = tg$sigma_target[match(tname, tg$target)])
  imp <- as.numeric(em$implausibility(des[, rn], z))       # |z-E|/sqrt(var+sigma^2)
  upd <- imp > max_imp
  argmax[upd] <- tname; max_imp <- pmax(max_imp, imp)
  rm(em); if (k %% 20 == 0) { gc(verbose=FALSE)
    cat(sprintf("   [%d/%d] %s  (%.1f min)\n", k, length(active), tname,
                as.numeric(difftime(Sys.time(), t0, units="mins")))) }
}
write.csv(data.frame(point=seq_len(N), max_imp=max_imp, argmax=argmax),
          sprintf("%s/w2_rescore_sim%d.csv", OUT, SIM), row.names=FALSE)

q <- quantile(max_imp, c(0,.05,.25,.5,.75,.95,1))
frac_ok <- mean(max_imp <= CUTOFF); n_over <- sum(max_imp > CUTOFF)
cat(sprintf("\n=== sim%d RE-SCORE ===\n", SIM))
cat(sprintf("  active targets: %d\n", length(active)))
cat(sprintf("  frac max-implausibility <= %d : %.4f  (n>cutoff = %d)\n", CUTOFF, frac_ok, n_over))
cat(sprintf("  max-imp dist [min,5,25,50,75,95,max] = [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n",
            q[1],q[2],q[3],q[4],q[5],q[6],q[7]))
if (n_over > 0) cat(sprintf("  points over cutoff: %d, worst exceedance = %.3f (max_imp %.3f)\n",
                            n_over, max(max_imp)-CUTOFF, max(max_imp)))
tt <- sort(table(argmax), decreasing=TRUE)
cat("  top-10 argmax (constraining) targets:\n")
for (i in seq_len(min(10, length(tt))))
  cat(sprintf("    %-14s %d (%.1f%%)\n", names(tt)[i], tt[i], 100*tt[i]/N))
