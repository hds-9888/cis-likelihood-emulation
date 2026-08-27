#!/usr/bin/env Rscript
# item 1 probe: does TRAIN_N=1000 fit a peak-week target as well as 2000, at a
# fraction of the cost? builds the same peak target (max-val) per-target at
# TRAIN_N in {1000,2000}, reporting n_active + adj_r2 + elapsed for each. the 2000
# row should reproduce the eq smoke (prev_w18_s1: ~31 min, n_active 18, adj_r2 0.479)
# as a consistency check; the 1000 row is the new datum. read-only inputs; writes
# only a small timing txt.
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(reticulate); library(hmer) })
args <- commandArgs(trailingOnly = TRUE)
SIM <- if (length(args) >= 1) as.integer(args[1]) else 2L
OUT_DIR <- "results/hmer_weekly"
TIMING <- file.path(OUT_DIR, "trainn_probe.txt")
tw <- function(...) { s <- sprintf(...); cat(s, "\n"); write(s, TIMING, append = TRUE); flush.console() }
writeLines(sprintf("# trainn probe sim=%d", SIM), TIMING)

np <- import("numpy")
out <- np$load(sprintf("%s/wkprev_sim%d.npy", OUT_DIR, SIM))
params <- read.csv(sprintf("%s/wkprev_sim%d_params.csv", OUT_DIR, SIM))
tnames <- as.vector(t(outer(0:20, 0:5, function(w, s) sprintf("prev_w%02d_s%d", w, s))))
colnames(out) <- tnames
pnames <- colnames(params); input_data <- cbind(params, as.data.frame(out))
ranges <- setNames(lapply(params, function(x) c(min(x), max(x))), pnames)
tg <- read.csv(sprintf("%s/targets_sim%d.csv", OUT_DIR, SIM))
peak <- tg$target[which.max(tg$val)]
tw("sim=%d  peak target=%s (val=%.5f)", SIM, peak, max(tg$val))

diag_one <- function(em) list(
  n_active = as.integer(sum(em$active_vars)),
  adj_r2 = tryCatch(summary(em$model)$adj.r.squared, error = function(e) NA_real_))

for (TN in c(1000L, 2000L)) {
  set.seed(SIM)                                  # same seeding convention as the build
  tr <- sort(sample(seq_len(nrow(input_data)), TN))
  df <- input_data[tr, ]
  tw("[build] TRAIN_N=%d ...", TN)
  el <- system.time(res <- emulator_from_data(input_data = df, output_names = peak,
                                              ranges = ranges, verbose = FALSE))[["elapsed"]]
  d <- diag_one(res[[peak]])
  tw("TRAIN_N=%d: elapsed=%.1f s (%.2f min)  n_active=%d  adj_r2=%.6f",
     TN, el, el / 60, d$n_active, d$adj_r2)
}
tw("PROBE_DONE")
