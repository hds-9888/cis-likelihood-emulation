"""two figures, read-only on the stored chains.
 (1) fig_emulator_loglik_escape: emulator predicted logL vs iteration, 4 chains, 6 panels
     (GP top / NN bottom; datasets 74,58,2). full run incl burn-in, subsampled by F for render.
 (2) fig_emulator_caterpillar_sim{S}: per-chain posterior mean shift from reference (ref-SD),
     4 markers per parameter per emulator, GP and NN distinguishable, +/-1 band.
the emulator logL is re-evaluated at the (subsampled) stored thetas; nothing else re-run.
"""
import os, sys, json
sys.path.insert(0,"CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0,"CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import _s3_emulator_wrappers as W
from _s2_josh_reference import load_josh_reference

FULL_DIR={"GP":"results/stage3_emulator_mcmc/full",
          "NN":"results/nn_es3000/stage3_emulator_mcmc/full"}    # ES NN chains live under nn_es3000
NN_MODELS="results/nn_es3000/stage3_emulator_mcmc/models"        # ES-3000 ensembles (not the 300-epoch default)
FIGDIR="results/figures/results_chapter_v2"
SCRATCH=os.environ.get("STAGE5_SCRATCH","results/stage3_emulator_mcmc/ref_cache")
CM=1/2.54; F=int(os.environ.get("ESCAPE_F","250"))  # render subsample factor -> 4000/chain (env-overridable)
CHAINCOL=["#0072B2","#E69F00","#009E73","#CC79A7"]
NAMES=[str(n) for n in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]
REFMEAN_LL={74:-2161.0, 58:-1532.1, 2:-862.3}      # true logL at reference mean (from the check)
GP={2:("ratquad",5),58:("ratquad",5),74:("ratquad",2)}
NN={2:4,58:3,74:2}
refs={s:np.asarray(load_josh_reference(s,SCRATCH,verbose=False)["X"],float) for s in (2,58,74)}
def save(fig,name):
    sub="mechanism" if name.startswith("fig_emulator_loglik") else "posterior_comparison"  # bychain caterpillars -> posterior_comparison
    d=f"results/figures/05_emulator_mcmc/{sub}"; os.makedirs(d,exist_ok=True)
    for ext in ("pdf","png"): fig.savefig(f"{d}/{name}.{ext}",dpi=200 if ext=="png" else None,bbox_inches="tight")
    plt.close(fig)

from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.transforms import blended_transform_factory
BURN=500000

# figure 1: compute the logL trajectories once, render shared + unshared
PANEL={}   # (row,col) -> (it, list-of-4-chain-ll-arrays, fam, sim)
for col,s in enumerate((74,58,2)):
    for row,(fam,tag) in enumerate([("GP",f"gp_ratquad_sim{s}_rep{GP[s][1]}"),("NN",f"nn_nn_tuned_sim{s}_rep{NN[s]}")]):
        loglik,_=W.build_gp_wrapper(GP[s][0],s,GP[s][1]) if fam=="GP" else W.build_nn_wrapper(s,NN[s],model_dir=NN_MODELS)
        lls=[]; it=None
        for ci in range(4):
            ch=np.load(f"{FULL_DIR[fam]}/{tag}/chain{ci}_full.npy")[::F]  # full incl burn-in, subsampled by F
            it=np.arange(len(ch))*F
            lls.append(np.array([loglik(t) for t in ch]))
        PANEL[(row,col)]=(it,lls,fam,s)

for (r,c),(it,lls,fam,s) in sorted(PANEL.items()):
    print(f"panel {fam} sim{s}: max logL over 4 chains = {max(l.max() for l in lls):.4g}", flush=True)

YTICKS=[-1e4,-1e3,1e3,1e4,1e5,1e6]     # explicit; no 0 (the solid line marks it)
def _yfmt(x,_):
    if x==0: return ""
    k=int(round(np.log10(abs(x))))
    return (f"$-10^{{{k}}}$" if x<0 else f"$10^{{{k}}}$")

def render_escape(sharey,name):
    fig,axes=plt.subplots(2,3,figsize=(22*CM,12.5*CM),sharex=True,sharey=sharey,constrained_layout=True)
    for (row,col),(it,lls,fam,s) in PANEL.items():
        ax=axes[row,col]
        for ci in range(4): ax.plot(it,lls[ci],color=CHAINCOL[ci],lw=0.4,alpha=0.85)
        ax.axhline(0,color="k",lw=1.2)                                  # impossible-region boundary
        ax.axhline(REFMEAN_LL[s],color="0.35",ls="--",lw=1.0)          # true logL at reference mean
        ax.set_yscale("symlog",linthresh=5000)
        ax.yaxis.set_major_locator(FixedLocator(YTICKS))
        ax.yaxis.set_major_formatter(FuncFormatter(_yfmt))
        ax.set_title(f"{fam} — synthetic dataset {s}",fontsize=8)
        if row==1: ax.set_xlabel("iteration (incl. burn-in)")
    # annotation immediately above the zero line, top-left panel
    a=axes[0,0]; bt=blended_transform_factory(a.transAxes,a.transData)
    a.text(0.03,0,"logL = 0 (impossible: logL is a sum of log-probabilities)",transform=bt,
           va="bottom",ha="left",fontsize=6)
    fig.supylabel("emulator predicted log likelihood",fontsize=9)
    save(fig,name)
render_escape(False,"fig_emulator_loglik_escape")
render_escape(True,"fig_emulator_loglik_escape_sharedy")
print("wrote fig_emulator_loglik_escape (unshared + _sharedy)")

if os.environ.get("ESCAPE_ONLY_FIG1")=="1":         # regenerate only the escape figures (skip caterpillar)
    raise SystemExit(0)

# figure 2: per-chain caterpillar. compute once, render 3 singles + 1 combined
PC={}   # sim -> {"GP":(4,31),"NN":(4,31)}
for s in (74,58,2):
    ref=refs[s]; rm=ref.mean(0); rs=ref.std(0,ddof=1)
    PC[s]={fam:np.array([[(np.load(f"{FULL_DIR[fam]}/{tag}/chain{ci}_full.npy")[BURN:,p].mean()-rm[p])/rs[p]
                          for p in range(31)] for ci in range(4)])
           for fam,tag in [("GP",f"gp_ratquad_sim{s}_rep{GP[s][1]}"),("NN",f"nn_nn_tuned_sim{s}_rep{NN[s]}")]}
CATLEG=[Line2D([0],[0],marker="o",ls="",color="#0072B2",label="GP (per chain)"),
        Line2D([0],[0],marker="^",ls="",color="#E69F00",label="NN (per chain)")]
def draw_cat(ax,s):
    ax.axhspan(-1,1,color="0.85",alpha=0.6,zorder=0); ax.axhline(0,color="0.4",lw=0.8)
    ax.axhline(1,color="0.4",ls="--",lw=0.7); ax.axhline(-1,color="0.4",ls="--",lw=0.7)
    for fam,col,dx,mk in [("GP","#0072B2",-0.18,"o"),("NN","#E69F00",0.18,"^")]:
        for ci in range(4):
            ax.scatter(np.arange(31)+dx,PC[s][fam][ci],s=14,marker=mk,color=col,alpha=0.8,edgecolors="none")
    ax.set_yscale("symlog",linthresh=1)            # linear within +/-1 so the band is visible, log beyond
    ax.set_title(f"Synthetic dataset {s}",fontsize=9)
# three single-dataset figures
for s in (74,58,2):
    fig,ax=plt.subplots(figsize=(18*CM,7.5*CM),constrained_layout=True)
    draw_cat(ax,s)
    ax.set_ylabel("mean shift from reference (ref SD)")
    ax.set_xticks(range(31)); ax.set_xticklabels(NAMES,rotation=90,fontsize=6)
    ax.legend(handles=CATLEG,fontsize=7,frameon=False,loc="upper right")
    save(fig,f"fig_emulator_caterpillar_bychain_sim{s}")
# combined 3-panel figure
fig,axes=plt.subplots(3,1,figsize=(18*CM,19*CM),sharex=True,constrained_layout=True)
for ax,s in zip(axes,(74,58,2)):
    draw_cat(ax,s)
axes[0].legend(handles=CATLEG,fontsize=7,frameon=False,loc="upper right")
axes[-1].set_xticks(range(31)); axes[-1].set_xticklabels(NAMES,rotation=90,fontsize=6)
fig.supylabel("per-chain mean shift from reference (ref SD)",fontsize=9)
save(fig,"fig_emulator_caterpillar_bychain")
print("wrote fig_emulator_caterpillar_bychain (3 singles + combined)")
for s in (74,58,2):
    print(f"sim{s}: GP spread={np.abs(PC[s]['GP'].max(0)-PC[s]['GP'].min(0)).max():.3f}  "
          f"NN spread={np.abs(PC[s]['NN'].max(0)-PC[s]['NN'].min(0)).max():.3f}")
