#!/usr/bin/env Rscript
# EQUIVALENCE + per-target COST smoke for the crash-safe restructure of
# hmw_3_build_emulators.R. two questions:
#  (A) is per-target emulator_from_data(1 output) identical to the atomic
#      emulator_from_data(126 outputs) per target? (n_active + adj_r2 must match.)
#  (B) what does the per-target path COST on a real PEAK-week target, and how much
#      of that is fixed per-call overhead the atomic call amortises across outputs?
#      overhead ~= (t_flat + t_peak) - t_atomic ; marginal_peak ~= t_peak - t_flat
#      (a flat target's fit is trivial, so t_flat ~= the fixed per-call cost).
#
# defensive ordering: build+time the PEAK target per-target first and write its time
# to disk immediately, so even a timeout captures the one number that matters. then
# flat, then atomic, then compare. read-only on the running job's inputs; writes only
# eqsmoke_timing.txt (no emdiag/ems) -> cannot collide with 31513418.
#
# usage: Rscript _hmw_eq_smoke.R [SIM=2] [TRAIN_N=2000]
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(reticulate); library(hmer) })

args <- commandArgs(trailingOnly = TRUE)
SIM <- if (length(args) >= 1) as.integer(args[1]) else 2L
TRAIN_N <- if (length(args) >= 2) as.integer(args[2]) else 2000L
OUT_DIR <- "results/hmer_weekly"
TIMING <- file.path(OUT_DIR, "eqsmoke_timing.txt")
cat(sprintf("=== EQ SMOKE: sim=%d  TRAIN_N=%d ===\n", SIM, TRAIN_N))
writeLines(sprintf("# eq smoke sim=%d train_n=%d", SIM, TRAIN_N), TIMING)
tw <- function(...) { s <- sprintf(...); cat(s, "\n"); write(s, TIMING, append = TRUE); flush.console() }

# identical load + split to hmw_3_build_emulators.R
np <- import("numpy")
out <- np$load(sprintf("%s/wkprev_sim%d.npy", OUT_DIR, SIM))
params <- read.csv(sprintf("%s/wkprev_sim%d_params.csv", OUT_DIR, SIM))
stopifnot(nrow(out) == nrow(params), ncol(out) == 126L, ncol(params) == 31L)
tnames <- as.vector(t(outer(0:20, 0:5, function(w, s) sprintf("prev_w%02d_s%d", w, s))))
colnames(out) <- tnames
pnames <- colnames(params)
input_data <- cbind(params, as.data.frame(out))
ranges <- setNames(lapply(params, function(x) c(min(x), max(x))), pnames)
set.seed(SIM)
train_idx <- sort(sample(seq_len(nrow(input_data)), TRAIN_N))
train_df <- input_data[train_idx, ]

tg <- read.csv(sprintf("%s/targets_sim%d.csv", OUT_DIR, SIM))
flat <- "prev_w00_s0"
peak <- tg$target[which.max(tg$val)]
tw("flat target = %s (val=%.5f)", flat, tg$val[tg$target == flat])
tw("peak target = %s (val=%.5f)", peak, max(tg$val))
stopifnot(flat %in% tnames, peak %in% tnames)

diag_one <- function(em) {                      # identical to the build script
  av <- em$active_vars
  n_active <- if (is.null(av)) NA_integer_ else as.integer(sum(av))
  adjr2 <- tryCatch(summary(em$model)$adj.r.squared, error = function(e) NA_real_)
  list(n_active = n_active, adj_r2 = adjr2)
}
build <- function(names) emulator_from_data(input_data = train_df, output_names = names,
                                            ranges = ranges, verbose = FALSE)

# (1) PEAK per-target first — the number that matters, captured before anything else
tw("[measure] building PEAK per-target ...")
tp <- system.time(res_p <- build(peak))[["elapsed"]]
dp_peak <- diag_one(res_p[[peak]])
tw("PEAK per-target elapsed = %.1f s (%.2f min)   n_active=%s adj_r2=%.10f",
   tp, tp/60, dp_peak$n_active, dp_peak$adj_r2)

# (2) FLAT per-target (~ the fixed per-call cost)
tw("[measure] building FLAT per-target ...")
tf <- system.time(res_f <- build(flat))[["elapsed"]]
dp_flat <- diag_one(res_f[[flat]])
tw("FLAT per-target elapsed = %.1f s (%.2f min)   n_active=%s adj_r2=%.10f",
   tf, tf/60, dp_flat$n_active, dp_flat$adj_r2)

# (3) ATOMIC(flat,peak) — one call, both outputs (the old path)
tw("[measure] building ATOMIC c(flat,peak) ...")
ta <- system.time(res_a <- build(c(flat, peak)))[["elapsed"]]
da_flat <- diag_one(res_a[[flat]]); da_peak <- diag_one(res_a[[peak]])
tw("ATOMIC(2) elapsed = %.1f s (%.2f min)", ta, ta/60)

# equivalence
cat("\n================ EQUIVALENCE ================\n")
cmp <- function(nm, a, p) {
  na_ok <- identical(a$n_active, p$n_active); rd <- abs(a$adj_r2 - p$adj_r2)
  tw("  %-4s  n_active atomic=%s per-target=%s %s | adj_r2 |dt|=%.2e %s",
     nm, a$n_active, p$n_active, if (na_ok) "MATCH" else "*DIFFER*",
     rd, if (rd < 1e-9) "MATCH" else "*DIFFER*")
  na_ok && rd < 1e-9
}
ok <- cmp("flat", da_flat, dp_flat) && cmp("peak", da_peak, dp_peak)
tw("EQUIVALENCE: %s", if (ok) "PASS (per-target == atomic)" else "*** FAIL")

# cost model + BATCH recommendation
cat("\n================ COST / BATCH ================\n")
overhead <- (tf + tp) - ta                      # ~ one fixed per-call setup
marg_peak <- tp - tf                            # ~ marginal fit cost of a peak target
tw("fixed per-call overhead ~= (tf+tp)-ta = %.1f s (%.2f min)", overhead, overhead/60)
tw("marginal peak fit ~= tp-tf = %.1f s (%.2f min)", marg_peak, marg_peak/60)
tw("=> BATCH=1 full sim (126) ~= 126*overhead + sum(marginal) ; BATCH=B pays overhead ceil(126/B)x")
if (overhead > 0.25 * tp) {
  tw("*** per-call overhead MATERIAL (> 25%% of a peak target) -> use BATCH>1 (see proposed wall)")
} else {
  tw("per-call overhead small -> BATCH=1 fine")
}
cat("\nEQSMOKE_DONE\n")
