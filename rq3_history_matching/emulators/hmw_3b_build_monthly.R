#!/usr/bin/env Rscript
# MONTHLY-aggregation probe, step 2: build the 30 MONTHLY hmer emulators for one sim.
#
# A focused, parallel-namespace copy of hmw_3's crash-safe build — it touches no weekly
# artefact. the point is a like-for-like measurement of weekly vs monthly aggregation, so
# everything except the output binning is held identical to the weekly build:
#   * same parameters + same 31-d box (ranges from wkprev_sim{S}_params.csv).
#   * same 2,000-row train split — reused verbatim from split_sim{S}.rds (the object hmw_3
#     wrote), so the monthly emulators see exactly the design rows the weekly ones did.
#   * same emulator_from_data defaults (order / active-variable selection), same per-target
#     crash-safe pattern (.rds via tmp+rename first, then the diag row -> a row on disk
#     guarantees its .rds).
# only the targets differ: 30 monthly outputs (mprev_sim{S}.npy) built by hmw_month_prep.py
# as an exact test-weighted re-aggregation of the weekly pool (no simulator).
#
# inputs  (all present before this runs): mprev_sim{S}.npy, wkprev_sim{S}_params.csv,
#          targets_month_sim{S}.csv, split_sim{S}.rds.
# outputs (month namespace): ems_month_sim{S}/em_*.rds, emdiag_month_sim{S}.csv,
#          emulators_month_wave1_sim{S}.rds.
#
# usage: Rscript hmw_3b_build_monthly.R SIM [BATCH=1]
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(reticulate); library(hmer) })

args <- commandArgs(trailingOnly = TRUE)
SIM <- as.integer(args[1])
BATCH <- if (length(args) >= 2) as.integer(args[2]) else 1L
stopifnot(SIM %in% c(74L, 58L, 2L))
OUT_DIR <- "results/hmer_weekly"
N_TARGETS <- 30L
cat(sprintf("=== hmw_3b MONTHLY build: sim=%d  N_TARGETS=%d  BATCH=%d ===\n",
            SIM, N_TARGETS, BATCH))

# inputs
np <- import("numpy")
out <- np$load(sprintf("%s/mprev_sim%d.npy", OUT_DIR, SIM))          # (10000, 30)
params <- read.csv(sprintf("%s/wkprev_sim%d_params.csv", OUT_DIR, SIM)) # shared with weekly
tg <- read.csv(sprintf("%s/targets_month_sim%d.csv", OUT_DIR, SIM))
stopifnot(nrow(out) == nrow(params), ncol(out) == N_TARGETS,
          ncol(params) == 31L, nrow(tg) == N_TARGETS)

tnames <- tg$target                                    # prev_m{m}_s{s}, month-major
stopifnot(!any(duplicated(tnames)))
colnames(out) <- tnames
pnames <- colnames(params)
input_data <- cbind(params, as.data.frame(out))
ranges <- setNames(lapply(params, function(x) c(min(x), max(x))), pnames)

# same split as the weekly build (reused, not re-drawn)
split <- readRDS(sprintf("%s/split_sim%d.rds", OUT_DIR, SIM))
train_idx <- as.integer(split$train_idx); val_idx <- as.integer(split$val_idx)
TRAIN_N <- length(train_idx)
stopifnot(TRAIN_N == 2000L, length(val_idx) == nrow(params) - TRAIN_N)
train_df <- input_data[train_idx, ]
use_targets <- tnames
cat(sprintf("train=%d  val=%d (reused from split_sim%d.rds)  building %d monthly emulators...\n",
            TRAIN_N, length(val_idx), SIM, length(use_targets)))

# crash-safe build (mirrors hmw_3)
diag_path <- sprintf("%s/emdiag_month_sim%d.csv", OUT_DIR, SIM)
combined_path <- sprintf("%s/emulators_month_wave1_sim%d.rds", OUT_DIR, SIM)
ems_dir <- sprintf("%s/ems_month_sim%d", OUT_DIR, SIM)
dir.create(ems_dir, showWarnings = FALSE, recursive = TRUE)
DIAG_COLS <- c("target", "n_active", "adj_r2", "val", "sigma_target", "zero_count",
               "month", "stratum")

diag_one <- function(em) {
  av <- em$active_vars
  list(n_active = if (is.null(av)) NA_integer_ else as.integer(sum(av)),
       adj_r2 = tryCatch(summary(em$model)$adj.r.squared, error = function(e) NA_real_))
}
mk_row <- function(t, n_active, adj_r2) {
  tr <- tg[tg$target == t, ]
  data.frame(target = t, n_active = n_active, adj_r2 = adj_r2, val = tr$val[1],
             sigma_target = tr$sigma_target[1], zero_count = tr$zero_count[1],
             month = tr$month[1], stratum = tr$stratum[1],
             stringsAsFactors = FALSE)[, DIAG_COLS]
}
append_row <- function(row) {
  new <- !file.exists(diag_path)
  write.table(row, diag_path, sep = ",", append = !new, col.names = new,
              row.names = FALSE, quote = TRUE)
}

already_complete <- FALSE
if (file.exists(diag_path) && file.exists(combined_path)) {
  nd <- tryCatch(nrow(read.csv(diag_path)), error = function(e) 0L)
  if (!is.na(nd) && nd >= N_TARGETS) {
    cat(sprintf("sim%d MONTHLY ALREADY COMPLETE (%d rows + combined) — skipping.\n", SIM, nd))
    already_complete <- TRUE
  }
}

if (!already_complete) {
  done <- character(0)
  if (file.exists(diag_path)) {
    ed <- tryCatch(read.csv(diag_path, colClasses = "character"), error = function(e) NULL)
    if (!is.null(ed) && "target" %in% names(ed)) done <- ed$target
  }
  todo <- use_targets[!(use_targets %in% done)]
  cat(sprintf("resume: %d/%d on disk; building %d more (BATCH=%d)...\n",
              length(done), length(use_targets), length(todo), BATCH))

  t0 <- Sys.time(); built <- 0L
  chunks <- if (length(todo)) split(todo, ceiling(seq_along(todo) / BATCH)) else list()
  for (ch in chunks) {
    res <- emulator_from_data(input_data = train_df, output_names = ch,
                              ranges = ranges, verbose = FALSE)
    for (t in ch) {
      em <- res[[t]]
      d <- diag_one(em)
      rds_t <- file.path(ems_dir, sprintf("em_%s.rds", t))
      tmp_t <- paste0(rds_t, ".tmp"); saveRDS(em, tmp_t); file.rename(tmp_t, rds_t)
      append_row(mk_row(t, d$n_active, d$adj_r2))
      built <- built + 1L
    }
    cat(sprintf("  [%d/%d] built through %s  (%.1f min)\n",
                length(done) + built, length(use_targets), ch[length(ch)],
                as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  }
  cat(sprintf("built %d monthly emulators in %.1f min\n", built,
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))

  ems <- setNames(lapply(use_targets, function(t)
           readRDS(file.path(ems_dir, sprintf("em_%s.rds", t)))), use_targets)
  tmpc <- paste0(combined_path, ".tmp"); saveRDS(ems, tmpc); file.rename(tmpc, combined_path)
  cat(sprintf("assembled %s (%d emulators)\n", combined_path, length(ems)))
}

# report
diag <- read.csv(diag_path); diag <- diag[order(match(diag$target, use_targets)), ]
b <- diag$n_active
cat(sprintf("\n--- MONTHLY build report sim%d ---\n", SIM))
cat(sprintf("  active vars (of 31): <5:%d  5-15:%d  15-25:%d  >25:%d\n",
            sum(b < 5, na.rm = TRUE), sum(b >= 5 & b <= 15, na.rm = TRUE),
            sum(b > 15 & b <= 25, na.rm = TRUE), sum(b > 25, na.rm = TRUE)))
cat(sprintf("  adj_r2 [min, median, max] = [%.3f, %.3f, %.3f]\n",
            min(diag$adj_r2, na.rm = TRUE), median(diag$adj_r2, na.rm = TRUE),
            max(diag$adj_r2, na.rm = TRUE)))
cat(sprintf("  (weekly for contrast: adj_r2 median %.3f)\n",
            median(read.csv(sprintf("%s/emdiag_sim%d.csv", OUT_DIR, SIM))$adj_r2, na.rm = TRUE)))
writeLines("done", sprintf("HMW3B_DONE_sim%d.txt", SIM))
