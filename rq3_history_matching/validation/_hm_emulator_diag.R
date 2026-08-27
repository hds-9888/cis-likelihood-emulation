# read-only diagnostics on saved hmer emulators (no refit, no simulator).
# task 5: active parameters per target (wave-1). task 3a: per-point standardised errors
# (both waves) via hmer get_diagnostic(which_diag="se"). also records nugget (task 4).
.libPaths(c("~/R/library", .libPaths()))
suppressMessages(library(hmer)); suppressMessages(library(reticulate))
np <- import("numpy")
OUT <- "results/hmer_weekly"; SCR <- Sys.getenv("SCR")
tnames <- as.vector(t(outer(0:20, 0:5, function(w,s) sprintf("prev_w%02d_s%d", w, s))))
stopifnot(length(tnames) == 126)

se_path <- file.path(SCR, "hm_se_stats.csv")
av_path <- "results/active_parameter_counts_long.csv"   # one row per (sim,target) x 31 flags (wave-1)
cat("sim,wave,target,n_active,nugget,n_val,n_gt2,n_gt3,med_abs_se\n", file=se_path)
first_av <- TRUE

configs <- list(
  list(sim=74, wave=1, emdir="ems_sim74",       split="split_sim74.rds",       out="wkprev_sim74.npy",       par="wkprev_sim74_params.csv"),
  list(sim=58, wave=1, emdir="ems_sim58",       split="split_sim58.rds",       out="wkprev_sim58.npy",       par="wkprev_sim58_params.csv"),
  list(sim=2,  wave=1, emdir="ems_sim2",        split="split_sim2.rds",        out="wkprev_sim2.npy",        par="wkprev_sim2_params.csv"),
  list(sim=74, wave=2, emdir="ems_wave2_sim74", split="split_wave2_sim74.rds", out="wkprev_wave2_sim74.npy", par="wkprev_wave2_sim74_params.csv"),
  list(sim=58, wave=2, emdir="ems_wave2_sim58", split="split_wave2_sim58.rds", out="wkprev_wave2_sim58.npy", par="wkprev_wave2_sim58_params.csv")
)

for (cf in configs) {
  sp <- readRDS(file.path(OUT, cf$split))
  outM <- np$load(file.path(OUT, cf$out))            # (10000,126)
  par <- read.csv(file.path(OUT, cf$par))
  tg <- read.csv(file.path(OUT, sprintf("targets_sim%d.csv", cf$sim)))
  vi <- sp$val_idx
  cat(sprintf("=== sim %d wave %d : %d val points ===\n", cf$sim, cf$wave, length(vi)), file=stderr())
  for (ti in seq_len(126)) {
    t <- tnames[ti]
    em <- readRDS(file.path(OUT, cf$emdir, sprintf("em_%s.rds", t)))
    av <- em$active_vars
    n_active <- if (is.null(av)) NA_integer_ else as.integer(sum(av))
    nug <- tryCatch(as.numeric(em$corr$nugget), error=function(e) NA_real_)
    row <- which(tg$target == t)
    vdf <- cbind(par[vi, , drop=FALSE], setNames(data.frame(outM[vi, ti]), t))
    targ <- setNames(list(list(val = tg$val[row], sigma = tg$sigma_target[row])), t)
    se <- tryCatch(get_diagnostic(em, targ, vdf, which_diag="se", plt=FALSE)$error,
                   error=function(e) { cat("SE-ERR",t,conditionMessage(e),"\n",file=stderr()); rep(NA_real_,length(vi)) })
    ase <- abs(se)
    cat(sprintf("%d,%d,%s,%d,%.4g,%d,%d,%d,%.5f\n",
                cf$sim, cf$wave, t, n_active, nug, length(vi),
                sum(ase>2, na.rm=TRUE), sum(ase>3, na.rm=TRUE), median(ase, na.rm=TRUE)),
        file=se_path, append=TRUE)
    if (cf$wave == 1 && !is.null(av)) {                # task 5: active-var flags (wave-1)
      pnames <- names(av); if (is.null(pnames)) pnames <- names(em$ranges)
      avrow <- as.data.frame(as.list(as.integer(av))); names(avrow) <- pnames
      avrow <- cbind(data.frame(sim=cf$sim, target=t, n_active=n_active), avrow)
      write.table(avrow, av_path, sep=",", row.names=FALSE, col.names=first_av, append=!first_av)
      first_av <- FALSE
    }
    if (ti %% 20 == 0) cat(sprintf("  sim%d w%d: %d/126\n", cf$sim, cf$wave, ti), file=stderr())
  }
}
cat("DONE\n", file=stderr())
