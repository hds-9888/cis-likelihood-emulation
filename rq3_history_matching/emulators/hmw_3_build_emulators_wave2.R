#!/usr/bin/env Rscript
# wave-2 copy of hmw_3_build_emulators.R. only the input pool (wkprev_wave2_*) and the
# output namespaces (emdiag_wave2_*, emulators_wave2_*, split_wave2_*, ems_wave2_*, HMW3_DONE_wave2_*)
# differ; all build/resume/diagnostic logic is byte-identical, so wave-1 artefacts are untouched.
# layer-1 HM, step 3: build hmer Bayes-linear emulators on the 126 weekly targets.
# paper-faithful (Iskauskas et al.): emulator_from_data with default order /
# active-variable selection, on a train/validation split. build only — this does not
# run validation_diagnostics or implausibility (those are the next approvals). the
# validation indices are saved for that stage; the validation outputs are not touched
# here, so the reported R^2 is the training regression-surface fit only.
#
# reports per target: active-variable count and regression adj R^2, so weak weekly
# targets (near-all-31 active = fitting noise; low R^2) are visible before diagnostics.
#
# usage: Rscript hmw_3_build_emulators.R SIM [N_targets=126] [TRAIN_N=2000] [SMOKE=0]
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(reticulate); library(hmer) })

args <- commandArgs(trailingOnly = TRUE)
SIM <- as.integer(args[1])
N_TARGETS <- if (length(args) >= 2) as.integer(args[2]) else 126L
TRAIN_N <- if (length(args) >= 3) as.integer(args[3]) else 2000L
SMOKE <- if (length(args) >= 4) as.integer(args[4]) else 0L
OUT_DIR <- "results/hmer_weekly"
tag <- if (SMOKE == 1) "_smoke" else ""
cat(sprintf("=== hmw_3 build: sim=%d  N_TARGETS=%d  TRAIN_N=%d  smoke=%d ===\n",
            SIM, N_TARGETS, TRAIN_N, SMOKE))

# load layer-1 outputs (10000 x 126) + params (10000 x 31)
np <- import("numpy")
out <- np$load(sprintf("%s/wkprev_wave2_sim%d.npy", OUT_DIR, SIM))       # (10000,126)
params <- read.csv(sprintf("%s/wkprev_wave2_sim%d_params.csv", OUT_DIR, SIM))  # R mangles pi[0]->pi.0.
stopifnot(nrow(out) == nrow(params), ncol(out) == 126L, ncol(params) == 31L)

# target names in _hmw_common order: week-major (w 0..20), stratum-minor (s 0..5)
tnames <- as.vector(t(outer(0:20, 0:5, function(w, s) sprintf("prev_w%02d_s%d", w, s))))
stopifnot(length(tnames) == 126L)
colnames(out) <- tnames
pnames <- colnames(params)                     # mangled param names (consistent throughout)
input_data <- cbind(params, as.data.frame(out))
ranges <- setNames(lapply(params, function(x) c(min(x), max(x))), pnames)

# train/validation split (validation held for the next stage)
set.seed(SIM)
train_idx <- sort(sample(seq_len(nrow(input_data)), TRAIN_N))
val_idx <- setdiff(seq_len(nrow(input_data)), train_idx)
train_df <- input_data[train_idx, ]
use_targets <- tnames[seq_len(N_TARGETS)]
cat(sprintf("train=%d  val=%d  building %d emulators...\n",
            length(train_idx), length(val_idx), length(use_targets)))

# crash-safe / resumable build, one target at a time with incremental writes: a single
# emulator_from_data(output_names = all 126) call returns only after every target is
# built and saves nothing on a timeout.
# now: build in chunks of BATCH targets; after each target, saveRDS its emulator
# (tmp+rename) then append its diag row. because the .rds is written before the
# row, a row on disk guarantees its .rds on disk -> resume keys on row presence
# with no duplicate rows and no orphaned assembly. per-target build is equivalent
# to the single call: hmer fits each output independently (verify on the smoke).
# BATCH=1 (default) = strict per-target crash-safety; raise it only if a single-
# output emulator_from_data call carries material per-call overhead (smoke-timed).
BATCH <- if (length(args) >= 5) as.integer(args[5]) else 1L
diag_path <- sprintf("%s/emdiag_wave2_sim%d%s.csv", OUT_DIR, SIM, tag)
combined_path <- sprintf("%s/emulators_wave2_sim%d%s.rds", OUT_DIR, SIM, tag)
split_path <- sprintf("%s/split_wave2_sim%d%s.rds", OUT_DIR, SIM, tag)
ems_dir <- sprintf("%s/ems_wave2_sim%d%s", OUT_DIR, SIM, tag)   # per-target .rds
dir.create(ems_dir, showWarnings = FALSE, recursive = TRUE)

tg <- read.csv(sprintf("%s/targets_sim%d.csv", OUT_DIR, SIM))
DIAG_COLS <- c("target","n_active","adj_r2","val","sigma_target","zero_count","week","stratum")

diag_one <- function(em) {
  av <- em$active_vars
  n_active <- if (is.null(av)) NA_integer_ else as.integer(sum(av))
  adjr2 <- tryCatch(summary(em$model)$adj.r.squared, error = function(e) NA_real_)
  list(n_active = n_active, adj_r2 = adjr2)
}
mk_row <- function(t, n_active, adj_r2) {
  tr <- tg[tg$target == t, ]
  data.frame(target = t, n_active = n_active, adj_r2 = adj_r2, val = tr$val[1],
             sigma_target = tr$sigma_target[1], zero_count = tr$zero_count[1],
             week = tr$week[1], stratum = tr$stratum[1],
             stringsAsFactors = FALSE)[, DIAG_COLS]
}
append_row <- function(row) {                       # header once; append thereafter
  new <- !file.exists(diag_path)
  write.table(row, diag_path, sep = ",", append = !new, col.names = new,
              row.names = FALSE, quote = TRUE)
}

# sim-level skip: a sim already fully built (126 diag rows + combined rds) is not
# rebuilt. this is what lets the relaunch detect a sim that finished under the
# current (old end-only) run — e.g. sim58 — and skip it entirely.
already_complete <- FALSE
if (file.exists(diag_path) && file.exists(combined_path)) {
  nrows_done <- tryCatch(nrow(read.csv(diag_path)), error = function(e) 0L)
  if (!is.na(nrows_done) && nrows_done >= N_TARGETS) {
    cat(sprintf("sim%d ALREADY COMPLETE (%d diag rows + combined rds) — skipping build.\n",
                SIM, nrows_done))
    already_complete <- TRUE
  }
}

if (!already_complete) {
  # resume: targets whose diag row already exists are skipped (row => .rds present)
  done <- character(0)
  if (file.exists(diag_path)) {
    ed <- tryCatch(read.csv(diag_path, colClasses = "character"), error = function(e) NULL)
    if (!is.null(ed) && "target" %in% names(ed)) done <- ed$target
  }
  todo <- use_targets[!(use_targets %in% done)]
  cat(sprintf("resume: %d/%d targets already on disk; building %d more (BATCH=%d)...\n",
              length(done), length(use_targets), length(todo), BATCH))

  t0 <- Sys.time(); built <- 0L; introspected <- (SMOKE != 1)
  chunks <- if (length(todo)) split(todo, ceiling(seq_along(todo) / BATCH)) else list()
  for (ch in chunks) {
    res <- emulator_from_data(input_data = train_df, output_names = ch,
                              ranges = ranges, verbose = FALSE)
    for (t in ch) {
      em <- res[[t]]
      if (!introspected) {   # smoke: confirm field names on the first real object
        cat("\n--- INTROSPECT em ---\nnames:", paste(names(em), collapse = ", "),
            "\n active sum =", sum(em$active_vars),
            "  adj.r2 =", tryCatch(summary(em$model)$adj.r.squared,
                                   error = function(e) NA), "\n\n")
        introspected <- TRUE
      }
      d <- diag_one(em)
      rds_t <- file.path(ems_dir, sprintf("em_%s.rds", t))   # .rds first (tmp+rename)
      tmp_t <- paste0(rds_t, ".tmp"); saveRDS(em, tmp_t); file.rename(tmp_t, rds_t)
      append_row(mk_row(t, d$n_active, d$adj_r2))            # then the diag row
      built <- built + 1L
    }
    cat(sprintf("  [%d/%d] built through %s  (%.1f min elapsed)\n",
                length(done) + built, length(use_targets), ch[length(ch)],
                as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  }
  cat(sprintf("built %d new emulators in %.1f min\n", built,
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))

  # assemble the combined artefact the validation stage expects (tmp+rename) + split
  ems <- setNames(lapply(use_targets, function(t)
           readRDS(file.path(ems_dir, sprintf("em_%s.rds", t)))), use_targets)
  tmpc <- paste0(combined_path, ".tmp"); saveRDS(ems, tmpc); file.rename(tmpc, combined_path)
  saveRDS(list(train_idx = train_idx, val_idx = val_idx, seed = SIM, train_n = TRAIN_N),
          split_path)
  cat(sprintf("assembled %s (%d emulators) + %s\n",
              combined_path, length(ems), split_path))
}

# read the (now complete) diagnostics for the report
diag <- read.csv(diag_path)
diag <- diag[order(match(diag$target, use_targets)), ]

# report: active-variable distribution + weak targets
b <- diag$n_active
cat(sprintf("\n--- ACTIVE-VAR DISTRIBUTION (of 31), sim%d ---\n", SIM))
cat(sprintf("  <5: %d   5-15: %d   15-25: %d   >25: %d   [flag >25 = near-all]\n",
            sum(b < 5, na.rm=TRUE), sum(b >= 5 & b <= 15, na.rm=TRUE),
            sum(b > 15 & b <= 25, na.rm=TRUE), sum(b > 25, na.rm=TRUE)))
cat(sprintf("  n_active[min,median,max] = [%d, %g, %d]   adj_r2[min,median,max] = [%.3f, %.3f, %.3f]\n",
            min(b), median(b), max(b), min(diag$adj_r2), median(diag$adj_r2), max(diag$adj_r2)))
flagged <- diag[!is.na(diag$n_active) & diag$n_active > 25, ]
if (nrow(flagged)) {
  cat(sprintf("  >25-active targets (%d): weak weekly signal — target(val, n_active, adj_r2):\n", nrow(flagged)))
  for (i in seq_len(nrow(flagged)))
    cat(sprintf("    %s  val=%.4f  n_active=%d  adj_r2=%.3f  zero=%s\n",
        flagged$target[i], flagged$val[i], flagged$n_active[i], flagged$adj_r2[i], flagged$zero_count[i]))
}
# low-prevalence vs fit (the sim2 early-warning): correlate val with n_active / adj_r2
cat(sprintf("  cor(val, n_active)=%.3f   cor(val, adj_r2)=%.3f  (neg n_active / pos adj_r2 corr = low-prev targets fit worse)\n",
            cor(diag$val, diag$n_active, use="complete.obs"),
            cor(diag$val, diag$adj_r2, use="complete.obs")))
lowq <- diag[diag$val <= quantile(diag$val, 0.25), ]
highq <- diag[diag$val >= quantile(diag$val, 0.75), ]
cat(sprintf("  low-prev quartile:  mean n_active=%.1f  mean adj_r2=%.3f\n", mean(lowq$n_active), mean(lowq$adj_r2)))
cat(sprintf("  high-prev quartile: mean n_active=%.1f  mean adj_r2=%.3f\n", mean(highq$n_active), mean(highq$adj_r2)))
cat(sprintf("\nwrote %s + emulators_wave2_sim%d%s.rds + split_wave2_sim%d%s.rds\n",
            diag_path, SIM, tag, SIM, tag))
if (SMOKE == 0) writeLines("done", sprintf("HMW3_DONE_wave2_sim%d.txt", SIM))
