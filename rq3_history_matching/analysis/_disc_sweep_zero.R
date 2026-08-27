#!/usr/bin/env Rscript
# extend the discrepancy-budget sweep to the correctly-specified case (F_REL=0, C0=0) and
# the range up to production, purely arithmetically from the stored components
# (results/version_switch/disc_sweep/components_sim{S}.rds). no emulator re-evaluation.
# reads-only; writes a new namespace (disc_sweep_zero_*). production untouched.
#
# implausibility (identical to hmw_disc_components.R line 9):
#   I_t(x) = |E_t(x)-val_t| / sqrt(var_t(x) + binom_se_t^2 + (F_REL*val_t)^2 + C0^2)
# at F_REL=0,C0=0 the denominator is var[f] + binom_se^2 (emulator + binomial only).
.libPaths(c("~/R/library", .libPaths()))
ODIR <- "results/version_switch/disc_sweep"
CUTOFF <- 3
SIMS <- c(74L, 58L, 2L)
# settings: 4 new + the existing standard curve (recomputed for one consistent run)
settings <- list(c(0,0), c(0,0.002), c(0.025,0.002), c(0.05,0), c(0.05,0.002),
                 c(0.075,0.002), c(0.10,0.002), c(0.15,0.002), c(0.20,0.002))

sweep_all <- list(); decomp_all <- list(); nth_all <- list()
for (SIM in SIMS) {
  C <- readRDS(sprintf("%s/components_sim%d.rds", ODIR, SIM))
  val <- C$val; bse <- C$binom_se; NUM <- C$NUM; VAR <- C$VAR
  num_truth <- C$num_truth; var_truth <- C$var_truth; keep <- C$targets
  nT <- length(keep); N_GRID <- C$n_grid
  cat(sprintf("\n=== sim%d: %d gated targets, grid %d ===\n", SIM, nT, N_GRID))

  # step 1.5 division-by-zero / non-finite guard (at F_REL=0,C0=0)
  denom0_truth <- var_truth + bse^2
  denom0_grid_min <- min(VAR) + 0                      # VAR>0 guarantees grid denom>0 too
  n_bse0 <- sum(bse == 0); n_var0_truth <- sum(var_truth == 0); n_var0_grid <- sum(VAR == 0)
  cat(sprintf("  guard: binom_se==0 on %d targets; var_truth==0 on %d; VAR==0 cells %d; min(VAR)=%.3g\n",
              n_bse0, n_var0_truth, n_var0_grid, min(VAR)))
  if (any(denom0_truth <= 0)) stop("FATAL: zero truth-denominator at F=0,C0=0 — refusing to proceed")
  if (min(VAR) <= 0) stop("FATAL: non-positive emulator variance on grid — refusing to proceed")

  # step 1.4/1.6 the sweep
  for (s in settings) {
    F <- s[1]; C0 <- s[2]
    st2 <- bse^2 + (F*val)^2 + C0^2
    im <- do.call(pmax, lapply(seq_len(nT), function(j) abs(NUM[,j]) / sqrt(VAR[,j] + st2[j])))
    ti <- abs(num_truth) / sqrt(var_truth + st2)       # per-target truth I
    if (any(!is.finite(im)) || any(!is.finite(ti)))
      stop(sprintf("FATAL: non-finite implausibility at F=%.3f,C0=%.4f sim%d", F, C0, SIM))
    ti_sorted <- sort(ti, decreasing = TRUE)
    sweep_all[[length(sweep_all)+1]] <- data.frame(
      sim=SIM, F_REL=F, C0_ABS=C0, n_targets=nT,
      n_nroy=sum(im<=CUTOFF), nroy_frac=mean(im<=CUTOFF), grid_min_imp=min(im),
      truth_imp=ti_sorted[1], truth_imp_2nd=ti_sorted[2], truth_imp_3rd=ti_sorted[3],
      truth_in_nroy=ti_sorted[1]<=CUTOFF, n_over_at_truth=sum(ti>CUTOFF),
      binder=keep[which.max(ti)], stringsAsFactors=FALSE)
  }

  # step 2 denominator decomposition AT the TRUTH (production disc for context)
  disc_prod <- (0.10*val)^2 + 0.002^2                   # production discrepancy variance
  ev <- var_truth; ov <- bse^2                          # emulator var, observation var (at truth)
  tot_prod <- ev + ov + disc_prod
  decomp_all[[length(decomp_all)+1]] <- data.frame(
    sim=SIM, target=keep, val=val,
    emul_var=ev, binom_se2=ov, disc_var_prod=disc_prod,
    abs_num_truth=abs(num_truth),
    frac_emul_prod=ev/tot_prod, frac_binom_prod=ov/tot_prod, frac_disc_prod=disc_prod/tot_prod,
    # at F=0,C0=0: denom = emul_var + binom_se2
    frac_emul_zero=ev/(ev+ov), frac_binom_zero=ov/(ev+ov),
    I_zero=abs(num_truth)/sqrt(ev+ov), stringsAsFactors=FALSE)
}
sweep_df <- do.call(rbind, sweep_all)
decomp_df <- do.call(rbind, decomp_all)
write.csv(sweep_df,  sprintf("%s/disc_sweep_zero.csv", ODIR), row.names=FALSE)
write.csv(decomp_df, sprintf("%s/disc_decomp_truth.csv", ODIR), row.names=FALSE)

# step 1.6 headline per (setting, sim)
cat("\n================ SWEEP (per setting x sim) ================\n")
for (SIM in SIMS) {
  cat(sprintf("\n-- sim%d --\n", SIM))
  d <- sweep_df[sweep_df$sim==SIM, ]
  cat(sprintf("  %-14s %8s %10s %9s %9s %7s %s\n","F_REL/C0","NROY%","grid_min","truthI","2nd/3rd","nOver","binder"))
  for (i in seq_len(nrow(d))) cat(sprintf("  %.3f/%.4f %8.3f %10.3f %9.4f %5.2f/%.2f %5d  %s\n",
      d$F_REL[i], d$C0_ABS[i], 100*d$nroy_frac[i], d$grid_min_imp[i], d$truth_imp[i],
      d$truth_imp_2nd[i], d$truth_imp_3rd[i], d$n_over_at_truth[i], d$binder[i]))
}

# step 2 decomposition summary at truth
cat("\n================ DENOMINATOR DECOMPOSITION AT TRUTH ================\n")
for (SIM in SIMS) {
  d <- decomp_df[decomp_df$sim==SIM, ]
  cat(sprintf("\n-- sim%d (median relative contribution to denom-variance) --\n", SIM))
  cat(sprintf("  PRODUCTION (0.10/0.002): emul %.3f | binom %.3f | disc %.3f  (of total var)\n",
      median(d$frac_emul_prod), median(d$frac_binom_prod), median(d$frac_disc_prod)))
  cat(sprintf("  ZERO (0/0):              emul %.3f | binom %.3f            (of total var)\n",
      median(d$frac_emul_zero), median(d$frac_binom_zero)))
  cat(sprintf("  emul_var  [min,med,max]=[%.3g,%.3g,%.3g]\n", min(d$emul_var),median(d$emul_var),max(d$emul_var)))
  cat(sprintf("  binom_se2 [min,med,max]=[%.3g,%.3g,%.3g]\n", min(d$binom_se2),median(d$binom_se2),max(d$binom_se2)))
  cat(sprintf("  disc_prod [min,med,max]=[%.3g,%.3g,%.3g]\n", min(d$disc_var_prod),median(d$disc_var_prod),max(d$disc_var_prod)))
  dom <- c("emul","binom")[1+ (median(d$frac_binom_zero) > median(d$frac_emul_zero))]
  cat(sprintf("  -> at F=0,C0=0 the denominator is dominated by: %s (median)\n", dom))
  # step 2.10: targets over cutoff at the truth under zero discrepancy
  over <- d[d$I_zero > CUTOFF, ]
  if (nrow(over)) {
    over <- over[order(-over$I_zero), ]
    cat(sprintf("  TRUTH EXCLUDED at F=0,C0=0: %d targets over cutoff:\n", nrow(over)))
    for (i in seq_len(min(6,nrow(over)))) cat(sprintf("     %-14s I0=%.3f  |E-val|=%.4g  emul_var=%.3g binom_se2=%.3g (emul frac %.3f)\n",
        over$target[i], over$I_zero[i], over$abs_num_truth[i], over$emul_var[i], over$binom_se2[i], over$frac_emul_zero[i]))
  } else cat("  truth RETAINED at F=0,C0=0 (no target over cutoff)\n")
}
cat(sprintf("\nwrote %s/disc_sweep_zero.csv + disc_decomp_truth.csv\n", ODIR))
