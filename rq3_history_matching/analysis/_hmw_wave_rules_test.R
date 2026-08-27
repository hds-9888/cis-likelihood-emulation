#!/usr/bin/env Rscript
# unit tests for _hmw_wave_rules.R. no emulators, no simulator, no Slurm -- runs
# anywhere in ~1 s. exercises the 2.8 truth alarm boundary, the plateau rule, and
# the precedence between them.
source("rq3_history_matching/analysis/_hmw_wave_rules.R")

PASS <- 0L; FAIL <- 0L
chk <- function(label, got, want) {
  ok <- isTRUE(all.equal(got, want))
  cat(sprintf("  [%s] %-58s got=%-18s want=%s\n",
              if (ok) "PASS" else "FAIL", label, format(got), format(want)))
  if (ok) PASS <<- PASS + 1L else FAIL <<- FAIL + 1L
}

cat("=== truth-safety alarm (threshold 2.8, truth-only) ===\n")
# the headline requirement: 2.9 halts, 2.7 does not.
d29 <- wave_disposition(wave = 2L, frac_k = 0.010, frac_prev = 0.023, truth_imp = 2.9)
chk("truth_imp=2.9 -> status",        d29$status,        "TRUTH-SAFETY-STOP")
chk("truth_imp=2.9 -> wave rejected", d29$accept_wave_k, FALSE)
chk("truth_imp=2.9 -> final = wave 1", d29$final_wave,   1L)
chk("truth_imp=2.9 -> loop halts",    d29$continue_loop, FALSE)

d27 <- wave_disposition(wave = 2L, frac_k = 0.010, frac_prev = 0.023, truth_imp = 2.7)
chk("truth_imp=2.7 -> not a safety stop", d27$status != "TRUTH-SAFETY-STOP", TRUE)
chk("truth_imp=2.7 -> wave accepted",     d27$accept_wave_k, TRUE)
chk("truth_imp=2.7 -> loop continues",    d27$continue_loop, TRUE)

# boundary is inclusive: >= 2.8 fires.
chk("truth_imp=2.8 (exact) -> fires",
    wave_disposition(2L, 0.010, 0.023, 2.80)$status, "TRUTH-SAFETY-STOP")
chk("truth_imp=2.799 -> does not fire",
    wave_disposition(2L, 0.010, 0.023, 2.799)$status != "TRUTH-SAFETY-STOP", TRUE)

cat("\n=== alarm fires BELOW the exclusion cutoff (the asymmetry) ===\n")
# 2.85 is inside NROY by the I<=3 exclusion rule, yet must still halt the loop.
d285 <- wave_disposition(2L, 0.010, 0.023, 2.85)
chk("truth still formally in NROY (2.85 <= 3)", 2.85 <= CUTOFF, TRUE)
chk("...but wave is rejected anyway",           d285$accept_wave_k, FALSE)

cat("\n=== plateau rule (<10% shrink) ===\n")
chk("shrink 0.95 -> PLATEAU",
    wave_disposition(2L, 0.0219, 0.0230, 1.5)$status, "PLATEAU")
chk("shrink 0.95 -> wave ACCEPTED (converged, not rejected)",
    wave_disposition(2L, 0.0219, 0.0230, 1.5)$accept_wave_k, TRUE)
chk("shrink 0.50 -> CONTINUE",
    wave_disposition(2L, 0.0115, 0.0230, 1.5)$status, "CONTINUE")
chk("shrink exactly 0.90 -> PLATEAU (inclusive)",
    wave_disposition(2L, 0.0207, 0.0230, 1.5)$status, "PLATEAU")

cat("\n=== precedence: alarm beats plateau ===\n")
# A wave that both plateaued and tripped the alarm is rejected, not converged.
dboth <- wave_disposition(2L, 0.0219, 0.0230, 2.95)
chk("plateaued AND alarmed -> status", dboth$status, "TRUTH-SAFETY-STOP")
chk("plateaued AND alarmed -> rejected", dboth$accept_wave_k, FALSE)

cat("\n=== wave 1 has no predecessor ===\n")
chk("wave 1, frac_prev NA -> CONTINUE",
    wave_disposition(1L, 0.019, NA_real_, 1.58)$status, "CONTINUE")
chk("wave 1 alarm still applies",
    wave_disposition(1L, 0.019, NA_real_, 4.29)$status, "TRUTH-SAFETY-STOP")
chk("wave 1 alarm -> final_wave 0 (nothing retained)",
    wave_disposition(1L, 0.019, NA_real_, 4.29)$final_wave, 0L)

cat("\n=== max_waves ===\n")
chk("wave 3 of 3, still shrinking -> MAX-WAVES accepted",
    wave_disposition(3L, 0.004, 0.010, 1.5)$status, "MAX-WAVES")

cat("\n=== summary-row writer ===\n")
tmp <- tempfile(fileext = ".csv")
r1 <- append_wave_summary(tmp, 74L, 1L, 50000L, 950L, 0.019, NA_real_, 1.58, 1074L,
                          wave_disposition(1L, 0.019, NA_real_, 1.58))
r2 <- append_wave_summary(tmp, 74L, 2L, 50000L, 500L, 0.010, 0.019, 2.9, 1074L,
                          wave_disposition(2L, 0.010, 0.019, 2.9))
got <- read.csv(tmp)
chk("two rows appended",            nrow(got), 2L)
chk("wave-1 row not overwritten",   got$wave[1], 1L)
chk("wave-2 truth_alarm TRUE",      got$truth_alarm[2], TRUE)
chk("wave-2 truth_in_nroy TRUE (2.9<=3) but rejected",
    c(got$truth_in_nroy[2], got$accepted[2]), c(TRUE, FALSE))
chk("shrink recorded for wave 2",   round(got$shrink_vs_prev[2], 4), round(0.010/0.019, 4))
unlink(tmp)

cat(sprintf("\n==== %d passed, %d failed ====\n", PASS, FAIL))
if (FAIL > 0L) quit(status = 1L)
cat("HMW_WAVE_RULES_TEST_OK\n")
