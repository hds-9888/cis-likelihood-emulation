#!/usr/bin/env Rscript
# layer-1 HM, wave-loop bookkeeping + stopping logic (shared module).
#
# pure functions only -- no I/O beyond the summary-row append, no emulator loads.
# this is deliberately separable from the wave pipeline so the stopping rules can be
# unit-tested without a 29 GB emulator object present (see _hmw_wave_rules_test.R).
#
# two thresholds, different jobs -- do not conflate them:
#
#   CUTOFF = 3.0   exclusion cutoff. applied to every grid point, every wave, via
#                  nth_implausible(n = 1). this is what defines the NROY: a point
#                  survives iff I <= 3. locked; unchanged across waves.
#
#   TRUTH_ALARM = 2.8   TRUTH-only SAFETY monitor. applied to the single known true
#                  theta and to nothing else. it never excludes a grid point and never
#                  enters the NROY definition. it fires below the exclusion cutoff on
#                  purpose: if the truth's implausibility has climbed to 2.8 it is
#                  approaching exclusion, and the wave that did that is not trustworthy
#                  even though the truth is still formally inside NROY (2.8 <= 3).
#                  firing => TRUTH-SAFETY-STOP: reject wave k, retain wave k-1 as final.
#
# the asymmetry is the point. waiting for the truth to actually leave NROY (I > 3) would
# mean accepting the wave that expelled it. 2.8 is an early-warning margin.
#
# PLATEAU is a separate, non-safety condition: NROY shrank by <10% wave-over-wave, i.e.
# frac_k / frac_{k-1} > 0.9. it stops the loop having accepted wave k (converged), which
# is the opposite disposition from a truth-safety stop (wave k rejected).

CUTOFF <- 3.0    # locked exclusion cutoff, all points, all waves
TRUTH_ALARM <- 2.8    # truth-only safety monitor; not an exclusion cutoff
PLATEAU_REL <- 0.9    # shrink ratio above which the NROY has plateaued (<10% shrink)

# decide the disposition of a completed wave
# returns a list: status, accept_wave_k (logical), final_wave, continue_loop, reason.
#
#   status is one of
#     "TRUTH-SAFETY-STOP"  truth_imp >= TRUTH_ALARM -> wave k REJECTED, keep k-1
#     "PLATEAU"            shrink >= PLATEAU_REL    -> wave k accepted, converged
#     "CONTINUE"           neither                  -> wave k accepted, keep going
#
# precedence: the truth alarm is checked first and unconditionally. A wave that both
# plateaued and tripped the alarm is a rejected wave, not a converged one -- a tiny
# NROY that has squeezed the truth to the edge is the failure this rule exists to catch.
wave_disposition <- function(wave, frac_k, frac_prev, truth_imp, max_waves = 3L) {
  stopifnot(is.numeric(frac_k), length(frac_k) == 1L, !is.na(frac_k),
            is.numeric(truth_imp), length(truth_imp) == 1L, !is.na(truth_imp),
            wave >= 1L)

  if (truth_imp >= TRUTH_ALARM)
    return(list(
      status = "TRUTH-SAFETY-STOP", accept_wave_k = FALSE,
      final_wave = wave - 1L, continue_loop = FALSE,
      reason = sprintf(
        "truth implausibility %.4f >= alarm %.2f: wave %d REJECTED, retaining wave %d as final NROY",
        truth_imp, TRUTH_ALARM, wave, wave - 1L)))

  # shrink ratio is undefined at wave 1 (no predecessor) -- never a plateau there
  shrink <- if (is.na(frac_prev) || wave <= 1L) NA_real_ else frac_k / frac_prev

  if (!is.na(shrink) && shrink >= PLATEAU_REL)
    return(list(
      status = "PLATEAU", accept_wave_k = TRUE,
      final_wave = wave, continue_loop = FALSE,
      reason = sprintf(
        "NROY fraction %.4f%% vs %.4f%% = %.3f of previous (<10%% shrink): plateaued at wave %d",
        100 * frac_k, 100 * frac_prev, shrink, wave)))

  if (wave >= max_waves)
    return(list(
      status = "MAX-WAVES", accept_wave_k = TRUE,
      final_wave = wave, continue_loop = FALSE,
      reason = sprintf("wave %d = max_waves (%d): stopping with wave %d accepted",
                       wave, max_waves, wave)))

  list(status = "CONTINUE", accept_wave_k = TRUE, final_wave = wave, continue_loop = TRUE,
       reason = if (is.na(shrink))
                  sprintf("wave %d accepted (no predecessor to compare)", wave)
                else sprintf("NROY shrank to %.3f of previous: continue", shrink))
}

# append one row to the per-sim wave summary
# append-only: an earlier wave's row is never rewritten, so the summary is an audit
# trail rather than a mutable state file.
append_wave_summary <- function(path, sim, wave, n_grid, n_nroy, frac_k, frac_prev,
                                truth_imp, grid_seed, disp) {
  row <- data.frame(
    sim = sim, wave = wave, n_grid = n_grid, n_nroy = n_nroy,
    nroy_frac = frac_k,
    shrink_vs_prev = if (is.na(frac_prev) || wave <= 1L) NA_real_ else frac_k / frac_prev,
    cutoff = CUTOFF,                       # exclusion cutoff (all points)
    truth_implausibility = truth_imp,
    truth_in_nroy = truth_imp <= CUTOFF,   # formal membership, at the exclusion cutoff
    truth_alarm_threshold = TRUTH_ALARM,   # truth-only monitor
    truth_alarm = truth_imp >= TRUTH_ALARM,
    status = disp$status,
    accepted = disp$accept_wave_k,
    final_wave = disp$final_wave,
    grid_seed = grid_seed,
    reason = disp$reason,
    stringsAsFactors = FALSE)
  write.table(row, path, sep = ",", row.names = FALSE,
              col.names = !file.exists(path), append = file.exists(path))
  row
}
