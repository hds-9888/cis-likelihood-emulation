#!/usr/bin/env Rscript
# TRAIN_N=1000 vs 2000 — HELD-OUT validation on representative targets (the decision
# gate, not the training-fit adj_r2 the probe reported). controlled nested design:
#   H          = 2000 held-out points (never trained on, both sizes)
#   train2000  = 2000 points from the remaining 8000
#   train1000  = the first 1000 of those 2000 (nested subset -> isolates size only)
# targets: flat (prev_w00_s0, val 0), mid (median-val week), peak (max-val week).
# per target x size: build emulator, predict on H, report HELD-OUT NRMSE + standardised
# error stats (mean|z|, frac|z|>3, sd(z); z=(pred-true)/emulator_sd) + n_active/adj_r2/time.
# read-only on wkprev inputs; writes only trainn_validate.txt. independent of the wave.
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(reticulate); library(hmer) })
args <- commandArgs(trailingOnly = TRUE)
SIM <- if (length(args) >= 1) as.integer(args[1]) else 2L
OUT_DIR <- "results/hmer_weekly"; TXT <- file.path(OUT_DIR, "trainn_validate.txt")
tw <- function(...) { s <- sprintf(...); cat(s, "\n"); write(s, TXT, append = TRUE); flush.console() }
writeLines(sprintf("# TRAIN_N held-out validation, sim=%d", SIM), TXT)

np <- import("numpy")
out <- np$load(sprintf("%s/wkprev_sim%d.npy", OUT_DIR, SIM))
params <- read.csv(sprintf("%s/wkprev_sim%d_params.csv", OUT_DIR, SIM))
tnames <- as.vector(t(outer(0:20, 0:5, function(w, s) sprintf("prev_w%02d_s%d", w, s))))
colnames(out) <- tnames; pnames <- colnames(params)
input_data <- cbind(params, as.data.frame(out))
ranges <- setNames(lapply(params, function(x) c(min(x), max(x))), pnames)
tg <- read.csv(sprintf("%s/targets_sim%d.csv", OUT_DIR, SIM))

flat <- "prev_w00_s0"
peak <- tg$target[which.max(tg$val)]
mid <- tg$target[which.min(abs(tg$val - median(tg$val[tg$val > 0])))]
TARGETS <- c(flat = flat, mid = mid, peak = peak)
for (nm in names(TARGETS)) tw("%-4s target = %s (val=%.5f)", nm, TARGETS[nm], tg$val[tg$target == TARGETS[nm]])

set.seed(SIM + 9999)
perm <- sample(seq_len(nrow(input_data)))
H <- perm[1:2000]                       # held-out (never trained)
pool <- perm[2001:10000]
tr2000 <- pool[1:2000]; tr1000 <- pool[1:1000]   # nested
Hdf <- input_data[H, pnames, drop = FALSE]
tw("\nheld-out N=%d ; train1000 nested in train2000 ; disjoint from H", length(H))

diag_one <- function(em) list(
  na = as.integer(sum(em$active_vars)),
  ar = tryCatch(summary(em$model)$adj.r.squared, error = function(e) NA_real_))

evaluate <- function(target, size, tr_idx) {
  t0 <- Sys.time()
  ems <- emulator_from_data(input_data = input_data[tr_idx, ], output_names = target,
                            ranges = ranges, verbose = FALSE)
  el <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
  em <- ems[[target]]; d <- diag_one(em)
  pred <- em$get_exp(Hdf)
  pv <- tryCatch(em$get_cov(Hdf, full_cov = FALSE), error = function(e) em$get_cov(Hdf))
  psd <- sqrt(pmax(as.numeric(pv), .Machine$double.eps))
  true <- out[H, target]
  rmse <- sqrt(mean((pred - true)^2)); rng <- max(true) - min(true)
  nrmse <- if (rng > 0) rmse / rng else NA_real_
  z <- (pred - true) / psd
  list(size = size, na = d$na, ar = d$ar, nrmse = nrmse, rmse = rmse,
       mzabs = mean(abs(z)), frac3 = mean(abs(z) > 3), sdz = sd(z), t = el)
}

tw("\n%-6s %-14s %5s %6s %5s %11s %10s %7s %8s %6s %6s",
   "sizeN", "target", "nact", "adjR2", "", "heldNRMSE", "rmse", "mean|z|", "frac|z|>3", "sd(z)", "min")
res <- list()
for (nm in names(TARGETS)) {
  target <- TARGETS[nm]
  for (sz in c(1000L, 2000L)) {
    r <- evaluate(target, sz, if (sz == 1000L) tr1000 else tr2000)
    res[[paste(nm, sz)]] <- r
    tw("%-6d %-14s %5d %6.3f %5s %11.5f %10.1f %7.2f %8.3f %6.2f %6.1f",
       sz, sprintf("%s(%s)", nm, target), r$na, r$ar, "", r$nrmse, r$rmse, r$mzabs, r$frac3, r$sdz, r$t)
  }
}

tw("\n=== HELD-OUT NRMSE ratio 1000/2000 per target (>1 => 1000 worse) ===")
worse <- FALSE
for (nm in names(TARGETS)) {
  a <- res[[paste(nm, 1000)]]; b <- res[[paste(nm, 2000)]]
  ratio <- a$nrmse / b$nrmse
  flag <- if (ratio > 1.10) "  <-- 1000 materially WORSE (>10%)" else ""
  if (ratio > 1.10) worse <- TRUE
  tw("  %-4s (%s): held NRMSE 1000=%.5f  2000=%.5f  ratio=%.3f%s", nm, TARGETS[nm], a$nrmse, b$nrmse, ratio, flag)
}
tw("\nVERDICT: %s", if (worse) "1000 meaningfully worse on >=1 target -> STAY at 2000"
   else "1000 held-out indistinguishable from 2000 -> waves 2+ can switch to 1000 (~2.7x cheaper)")
tw("VALIDATE_DONE")
