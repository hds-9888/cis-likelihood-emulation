# read-only hmer diagnostics over held-out points (no refit, no simulator).
# one predict/target (get_exp+get_cov); se/coverage/classification derived exactly as
# hmer get_diagnostic (validated bit-identical vs valdiag). threshold 3; discrepancy
# c1=0.1,c0=0.002 enters via targets$sigma_target. resume at config (sim,wave) level.
# outputs (results/): hm_diag_perTarget.csv, hm_diag_config.csv, active_parameter_counts_long.csv
.libPaths(c("~/R/library", .libPaths()))
suppressMessages(library(hmer)); suppressMessages(library(reticulate))
np <- import("numpy")
OUT <- "results/hmer_weekly"
PT <- "results/hm_diag_perTarget.csv"
CFG <- "results/hm_diag_config.csv"
AV <- "results/active_parameter_counts_long.csv"
tnames <- as.vector(t(outer(0:20, 0:5, function(w,s) sprintf("prev_w%02d_s%d", w, s))))

done_cfg <- character(0)
if (file.exists(CFG)) done_cfg <- read.csv(CFG)$config
pt_header <- !file.exists(PT)
cfg_header <- !file.exists(CFG)
av_header <- !file.exists(AV)

configs <- list(
  list(sim=74,wave=1,emdir="ems_sim74",      split="split_sim74.rds",      out="wkprev_sim74.npy",      par="wkprev_sim74_params.csv"),
  list(sim=58,wave=1,emdir="ems_sim58",      split="split_sim58.rds",      out="wkprev_sim58.npy",      par="wkprev_sim58_params.csv"),
  list(sim=2, wave=1,emdir="ems_sim2",       split="split_sim2.rds",       out="wkprev_sim2.npy",       par="wkprev_sim2_params.csv"),
  list(sim=74,wave=2,emdir="ems_wave2_sim74",split="split_wave2_sim74.rds",out="wkprev_wave2_sim74.npy",par="wkprev_wave2_sim74_params.csv"),
  list(sim=58,wave=2,emdir="ems_wave2_sim58",split="split_wave2_sim58.rds",out="wkprev_wave2_sim58.npy",par="wkprev_wave2_sim58_params.csv")
)

for (cf in configs) {
  key <- sprintf("sim%d_wave%d", cf$sim, cf$wave)
  if (key %in% done_cfg) { cat(key, "already done; skip\n", file=stderr()); next }
  sp<-readRDS(file.path(OUT,cf$split)); vi<-sp$val_idx
  outM<-np$load(file.path(OUT,cf$out)); par<-read.csv(file.path(OUT,cf$par))
  tg<-read.csv(file.path(OUT,sprintf("targets_sim%d.csv",cf$sim)))
  cat(sprintf("=== %s : %d val points ===\n",key,length(vi)),file=stderr())
  all_ase <- numeric(0)                       # accumulate |se| for exact pooled median
  ptrows <- vector("list",126)
  for (ti in seq_len(126)) {
    t<-tnames[ti]; em<-readRDS(file.path(OUT,cf$emdir,sprintf("em_%s.rds",t)))
    av<-em$active_vars; n_active<-if(is.null(av)) NA_integer_ else as.integer(sum(av))
    nug<-tryCatch(as.numeric(em$corr$nugget),error=function(e) NA_real_)
    row<-which(tg$target==t); vt<-tg$val[row]; st<-tg$sigma_target[row]
    vdf<-cbind(par[vi,,drop=FALSE], setNames(data.frame(outM[vi,ti]),t))
    ef<-em$get_exp(vdf); vf<-em$get_cov(vdf); z<-outM[vi,ti]
    di<-em$disc; disc2<-if(is.null(di)) 0 else (di$internal^2 + di$external^2)
    se<-(ef-z)/sqrt(vf+disc2); ase<-abs(se); all_ase<-c(all_ase,ase)
    cov3<-mean(abs(z-ef)<=3*sqrt(vf+disc2))
    I_em<-abs(ef-vt)/sqrt(vf+st^2+disc2); I_sim<-abs(z-vt)/sqrt(st^2)
    fe<-mean(I_em>3 & I_sim<=3); fr<-mean(I_em<=3 & I_sim>3)
    ptrows[[ti]]<-data.frame(sim=cf$sim,wave=cf$wave,target=t,n_active=n_active,nugget=nug,
      n_val=length(vi),n_gt2=sum(ase>2),n_gt3=sum(ase>3),med_abs_se=median(ase),
      coverage3=cov3,false_excl=fe,false_ret=fr)
    if (cf$wave==1 && !is.null(av)) {
      pn<-names(av); if(is.null(pn)) pn<-names(em$ranges)
      avrow<-cbind(data.frame(sim=cf$sim,target=t,n_active=n_active),setNames(as.data.frame(as.list(as.integer(av))),pn))
      write.table(avrow,AV,sep=",",row.names=FALSE,col.names=av_header,append=!av_header); av_header<-FALSE
    }
    if (ti%%30==0) cat(sprintf("  %s %d/126\n",key,ti),file=stderr())
  }
  ptdf<-do.call(rbind,ptrows)
  write.table(ptdf,PT,sep=",",row.names=FALSE,col.names=pt_header,append=!pt_header); pt_header<-FALSE
  # exact pooled config summary
  N<-length(all_ase)
  cfgrow<-data.frame(config=key,sim=cf$sim,wave=cf$wave,n_targets=126,n_val=length(vi),n_pairs=N,
    se_gt2_rate=mean(all_ase>2),se_gt3_rate=mean(all_ase>3),median_abs_se=median(all_ase),
    coverage3=mean(ptdf$coverage3),false_excl=mean(ptdf$false_excl),false_ret=mean(ptdf$false_ret))
  write.table(cfgrow,CFG,sep=",",row.names=FALSE,col.names=cfg_header,append=!cfg_header); cfg_header<-FALSE
  cat(sprintf("  [%s DONE] se>2=%.4f se>3=%.4f medabs=%.4f cov=%.4f fExcl=%.5f fRet=%.5f\n",
      key,cfgrow$se_gt2_rate,cfgrow$se_gt3_rate,cfgrow$median_abs_se,cfgrow$coverage3,cfgrow$false_excl,cfgrow$false_ret),file=stderr())
}
cat("ALL DONE\n",file=stderr())
