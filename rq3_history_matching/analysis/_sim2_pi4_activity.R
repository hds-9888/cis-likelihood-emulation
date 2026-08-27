#!/usr/bin/env Rscript
# read-only diagnosis: is pi[4] an active variable in sim2's wave-1 emulators, and does
# the truth (pi[4]=3.7647) sitting ~2.4% outside the design box (max 3.7393) compromise
# sim2's wave-1 truth-retention (I=1.539)?  tasks A (activity), B (influence), C (truth
# check).  reads the 126 per-target emulators ems_sim2/em_*.rds one at A time (~66 MB
# resident) — these are byte-identical to the components of emulators_wave1_sim2.rds
# (hmw_3 assembles the combined by readRDS-ing exactly these files, lines 142-143), so the
# numbers are identical while never holding the 8 GB combined resident on a login node.
.libPaths(c("~/R/library", .libPaths()))
suppressPackageStartupMessages({ library(hmer); library(reticulate) })
use_python(file.path(Sys.getenv("CONDA_PREFIX"), "bin", "python"), required = TRUE)

HM <- "results/hmer_weekly"; OUT <- "results/version_switch"; CUTOFF <- 3
PI4 <- 5L                                   # pi[4] index in active_vars / ranges
tg <- read.csv(sprintf("%s/targets_sim2.csv", HM))
stopifnot(nrow(tg) == 126L)
tnames <- tg$target

# truth vector (sim2) from sim_params.json, canonical order, mangled names
py_run_string("import json; _sp = json.load(open('data/sim_params.json'))")
tp <- py$`_sp`[[3]]                          # sim_params.json is 0-indexed by sim; sim2 -> [[3]]
truth <- c(unlist(tp$pi), unlist(tp$i0), unlist(tp$matrix_modifiers), unlist(tp$psir),
           unlist(tp$beta), unlist(tp$theta))
em1 <- readRDS(sprintf("%s/ems_sim2/em_prev_w00_s0.rds", HM))
rn <- names(em1$ranges); stopifnot(length(truth) == 31L, length(rn) == 31L)
names(truth) <- rn
cat(sprintf("truth pi[4] (%s) = %.6f\n", rn[PI4], truth[PI4]))
box_max_pi4 <- em1$ranges[[PI4]][2]; box_min_pi4 <- em1$ranges[[PI4]][1]
cat(sprintf("box pi[4] range = [%.6f, %.6f]  (edge used as clip = %.6f)\n",
            box_min_pi4, box_max_pi4, box_max_pi4))
stopifnot(rn[PI4] == "pi.4.")               # confirm pi[4] is index 5

truth_df <- as.data.frame(as.list(truth)); names(truth_df) <- rn
clip_df <- truth_df; clip_df[[PI4]] <- box_max_pi4        # pi[4] clipped to box edge

# single streaming pass over 126 emulators
active_mat <- matrix(FALSE, 126, 31, dimnames = list(tnames, rn))
n_active <- integer(126)
rows_B <- list()
imp_truth <- imp_clip <- var_truth <- var_clip <- exp_truth <- exp_clip <- numeric(126)
for (i in seq_len(126)) {
  t <- tnames[i]
  em <- if (i == 1) em1 else readRDS(sprintf("%s/ems_sim2/em_%s.rds", HM, t))
  stopifnot(identical(em$output_name, t))
  av <- as.logical(em$active_vars); active_mat[i, ] <- av; n_active[i] <- sum(av)
  z <- list(val = tg$val[i], sigma = tg$sigma_target[i])
  imp_truth[i] <- as.numeric(em$implausibility(truth_df, z))
  imp_clip[i] <- as.numeric(em$implausibility(clip_df,  z))
  exp_truth[i] <- as.numeric(em$get_exp(truth_df)); exp_clip[i] <- as.numeric(em$get_exp(clip_df))
  var_truth[i] <- as.numeric(em$get_cov(truth_df)); var_clip[i] <- as.numeric(em$get_cov(clip_df))
  if (av[PI4]) {                              # TASK B: coefficients on pi.4. terms
    bm <- em$beta_mu; terms <- names(bm)
    pi4_terms <- terms[grepl("pi\\.4\\.", terms)]
    coefs <- paste(sprintf("%s=%.4g", pi4_terms, bm[pi4_terms]), collapse="; ")
    sd_truth <- sqrt(var_truth[i])
    shift <- exp_truth[i] - exp_clip[i]       # E[f](truth) - E[f](clip) over pi[4] only
    rows_B[[t]] <- data.frame(target=t, u_sigma=em$u_sigma, pi4_terms=coefs,
                              exp_edge=exp_clip[i], exp_truth=exp_truth[i],
                              delta_exp=shift, sd_pred_truth=sd_truth,
                              shift_in_sd=shift/sd_truth, stringsAsFactors=FALSE)
  }
  rm(em); if (i %% 40 == 0) gc(verbose=FALSE)
}

# TASK A outputs
cat("\n===== TASK A: ACTIVITY =====\n")
cat(sprintf("pi[4] active on %d / 126 emulators\n", sum(active_mat[, PI4])))
pi4_on <- tnames[active_mat[, PI4]]
cat("  targets with pi[4] active:", if (length(pi4_on)) paste(pi4_on, collapse=", ") else "NONE", "\n")
cat("\nper-parameter active counts (ranked):\n")
pc <- sort(colSums(active_mat), decreasing=TRUE)
for (nm in names(pc)) cat(sprintf("  %-18s %3d %s\n", nm, pc[nm], if (nm==rn[PI4]) "<-- pi[4]" else ""))
cat(sprintf("\nactive-var count across 126: min=%d median=%g max=%d\n",
            min(n_active), median(n_active), max(n_active)))

# TASK B outputs
cat("\n===== TASK B: INFLUENCE WHERE pi[4] ACTIVE =====\n")
if (length(rows_B)) {
  B <- do.call(rbind, rows_B); B <- B[order(-abs(B$shift_in_sd)), ]
  write.csv(B, sprintf("%s/sim2_pi4_influence.csv", OUT), row.names=FALSE)
  for (i in seq_len(nrow(B))) cat(sprintf("  %-14s u_sigma=%.3g  [%s]  dExp=%.4g  sd=%.4g  shift=%.4f sd\n",
      B$target[i], B$u_sigma[i], B$pi4_terms[i], B$delta_exp[i], B$sd_pred_truth[i], B$shift_in_sd[i]))
  cat(sprintf("\nMAX |shift| (box-edge -> truth) over pi[4]-active targets = %.4f sd  on %s\n",
              max(abs(B$shift_in_sd)), B$target[which.max(abs(B$shift_in_sd))]))
} else cat("  pi[4] active on NO emulator — box violation has ZERO direct model effect.\n")
# also the max shift across ALL 126 (not just pi4-active): edge->truth changes nothing where pi4 inactive
shift_all <- (exp_truth - exp_clip) / sqrt(var_truth)
cat(sprintf("MAX |shift| across ALL 126 targets = %.4g sd on %s (0 where pi[4] inactive)\n",
            max(abs(shift_all)), tnames[which.max(abs(shift_all))]))

# TASK C outputs
cat("\n===== TASK C: TRUTH CHECK =====\n")
ia <- which.max(imp_truth); ib <- which.max(imp_clip)
cat(sprintf("(a) truth as-is (pi[4]=%.4f): max I = %.4f  argmax = %s\n", truth[PI4], imp_truth[ia], tnames[ia]))
cat(sprintf("(b) truth clipped (pi[4]=%.4f): max I = %.4f  argmax = %s\n", box_max_pi4, imp_clip[ib], tnames[ib]))
cat(sprintf("    difference (a)-(b) in max I = %.5f\n", imp_truth[ia]-imp_clip[ib]))
cat(sprintf("    per-target |I_truth - I_clip|: median=%.3g max=%.3g\n",
            median(abs(imp_truth-imp_clip)), max(abs(imp_truth-imp_clip))))
cat(sprintf("    predictive VAR truth vs clip: median ratio var_clip/var_truth=%.4f  max|rel diff|=%.3g\n",
            median(var_clip/var_truth), max(abs(var_clip/var_truth - 1))))

write.csv(data.frame(target=tnames, n_active=n_active, pi4_active=active_mat[,PI4],
                     imp_truth=imp_truth, imp_clip=imp_clip, var_truth=var_truth, var_clip=var_clip),
          sprintf("%s/sim2_pi4_truthcheck.csv", OUT), row.names=FALSE)
cat(sprintf("\nwrote %s/sim2_pi4_influence.csv + sim2_pi4_truthcheck.csv\n", OUT))
rm(em1); gc(verbose=FALSE)
