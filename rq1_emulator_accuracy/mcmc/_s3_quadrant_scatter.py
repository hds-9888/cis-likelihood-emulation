"""per-chain posterior-comparison exhibits (main text) plus a pooled version (appendix).

the pooled sd_ratio misrepresents the five non-converged runs (GP sim2/74 collapsed and
scattered, between-chain fraction ~0.99; NN wandering, within-chain ratio 15-19), so the
main exhibits use one point per (parameter, chain):
  x = |mean_emu_chain - mean_ref| / sd_ref   (Bevins eq.37 bias, per chain)
  y = sd(chain) / sd_ref                       (per chain)
only for the converged run (gp_ratquad sim58) is sd(chain) a posterior standard deviation;
for the other five it is the spread of the region one chain explored, so the y-axis is
defined in those neutral terms and never called a posterior width for them. read-only on the
stored chains and comparison.csv.
"""
import os, sys
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from _s2_josh_reference import load_josh_reference

FULL = "results/stage3_emulator_mcmc/full"
SCRATCH = "results/stage3_emulator_mcmc/ref_cache"
COMP = "results/stage3_emulator_mcmc/comparison.csv"
NULL = "results/reference_null_floor/null_floor.csv"
FIGDIR = "results/figures/05_emulator_mcmc/posterior_comparison"
NFDIR = "results/reference_null_floor"
CM = 1 / 2.54; BURN = 500_000
SIMS = (74, 58, 2)
C_GP, C_NN = "#0072B2", "#E69F00"
C_FAIL, C_NULL = "#D55E00", "0.45"
GP_REP = {2: 5, 58: 5, 74: 2}; NN_REP = {2: 4, 58: 3, 74: 2}
CONV = {74: False, 58: True, 2: False}          # converged run = gp_ratquad sim58 only
EXPECT_STRIP = {74: 0.307, 58: 0.165, 2: 0.249}
EXPECT_BAND = {74: 0.217, 58: 0.117, 2: 0.176}
XLIM = (0.03, 2500.0); YLIM = (0.005, 300.0)
NAMES = [str(n) for n in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]


def collect():
    """per-chain MS[fam][sim]=(4,31), SR[fam][sim]=(4,31); between-frac; pooled MS/SR."""
    MS = {"gp": {}, "nn": {}}; SR = {"gp": {}, "nn": {}}; BF = {"gp": {}, "nn": {}}
    POOL = {"gp": {}, "nn": {}}
    for s in SIMS:
        ref = np.asarray(load_josh_reference(s, SCRATCH, verbose=False)["X"], np.float64)
        rmean, rsd = ref.mean(0), ref.std(0, ddof=1)
        for fam, rep in [("gp", GP_REP[s]), ("nn", NN_REP[s])]:
            tag = f"{fam}_{'ratquad' if fam=='gp' else 'nn_tuned'}_sim{s}_rep{rep}"
            post = np.stack([np.load(f"{FULL}/{tag}/chain{ci}_full.npy")[BURN:] for ci in range(4)],
                            0).astype(np.float64)              # (4,n,31)
            cmean, csd = post.mean(1), post.std(1, ddof=1)     # (4,31)
            cvar = post.var(1)                                 # ddof=0 for LTV
            MS[fam][s] = (cmean - rmean) / rsd
            SR[fam][s] = csd / rsd
            btw = ((cmean - cmean.mean(0)) ** 2).mean(0); wth = cvar.mean(0)
            BF[fam][s] = btw / (wth + btw)
            pooled = post.reshape(-1, 31)
            POOL[fam][s] = (np.abs(pooled.mean(0) - rmean) / rsd, pooled.std(0, ddof=1) / rsd)
            del post, pooled
    return MS, SR, BF, POOL


def _regions(ax, strip, hw):
    ax.fill_between([1.0, XLIM[1]], YLIM[0], 1.0, facecolor=C_FAIL, alpha=0.13,
                    hatch="//////", edgecolor=C_FAIL, linewidth=0.0, zorder=0)
    ax.axvspan(XLIM[0], strip, facecolor=C_NULL, alpha=0.22, zorder=0.5)
    ax.axhspan(1.0 - hw, 1.0 + hw, facecolor=C_NULL, alpha=0.22, zorder=0.5)
    ax.axvline(1.0, color="0.3", ls="--", lw=1.0, zorder=1)
    ax.axhline(1.0, color="0.3", ls="--", lw=1.0, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)


YLAB = "chain SD / reference posterior SD"
LEG = [Line2D([0], [0], marker="o", ls="", mfc=C_GP, mec="k", mew=0.4, label="GP (ratquad)"),
       Line2D([0], [0], marker="^", ls="", mfc=C_NN, mec="k", mew=0.4, label="NN (tuned)"),
       Line2D([0], [0], marker="o", ls="", mfc="0.4", mec="k", mew=0.4, label="converged MCMC"),
       Line2D([0], [0], marker="o", ls="", mfc="none", mec="0.4", mew=1.1, label="not converged"),
       Patch(facecolor=C_FAIL, alpha=0.18, hatch="////", edgecolor=C_FAIL, label="failure region"),
       Patch(facecolor=C_NULL, alpha=0.22, label="reference MC floor (no claim)")]


def quadrant(MS, SR, POOL, nf):
    # main: per-chain
    fig, axes = plt.subplots(1, 3, figsize=(24 * CM, 9 * CM), sharex=True, sharey=True,
                             constrained_layout=True)
    counts = {}
    for ax, s in zip(axes, SIMS):
        strip = float(nf.loc[s, "A_worst_floor"]); hw = float(nf.loc[s, "A_ratio_interval_hw"])
        _regions(ax, strip, hw)
        xs, ys = [], []
        for fam, col, mk in [("gp", C_GP, "o"), ("nn", C_NN, "^")]:
            x = np.abs(MS[fam][s]).ravel(); y = SR[fam][s].ravel()
            xs.append(x); ys.append(y)
            if CONV[s] and fam == "gp":
                ax.scatter(x, y, s=16, marker=mk, facecolor=col, edgecolor="k", linewidth=0.3, zorder=3)
            else:
                ax.scatter(x, y, s=16, marker=mk, facecolor="none", edgecolor=col, linewidth=0.7,
                           alpha=0.85, zorder=3)
        X = np.concatenate(xs); Y = np.concatenate(ys)
        counts[s] = dict(fail=int(((X > 1) & (Y < 1)).sum()), strip=int((X <= strip).sum()),
                         band=int(((Y >= 1 - hw) & (Y <= 1 + hw)).sum()), n=int(X.size))
        ax.set_title(f"Synthetic dataset {s}\n(strip $\\leq${strip:.3f}, band $1\\pm${hw:.3f})", fontsize=8)
        ax.set_xlabel("|mean shift| from reference  (ref SD units)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel(YLAB, fontsize=8)
    axes[-1].legend(handles=LEG, fontsize=6.3, frameon=False, loc="lower right",
                    handletextpad=0.4, labelspacing=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIGDIR}/fig_emulator_quadrant_scatter.{ext}",
                    dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    # appendix: pooled
    comp = pd.read_csv(COMP); comp["absshift"] = comp.mean_shift_ref.abs()
    fig, axes = plt.subplots(1, 3, figsize=(24 * CM, 9 * CM), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, s in zip(axes, SIMS):
        strip = float(nf.loc[s, "A_worst_floor"]); hw = float(nf.loc[s, "A_ratio_interval_hw"])
        _regions(ax, strip, hw)
        for fam, col, mk in [("gp", C_GP, "o"), ("nn", C_NN, "^")]:
            d = comp[(comp.sim == s) & (comp.family == fam)]
            conv = (CONV[s] and fam == "gp")
            ax.scatter(d.absshift, d.sd_ratio_ref, s=26, marker=mk,
                       facecolor=col if conv else "none", edgecolor="k" if conv else col,
                       linewidth=0.4 if conv else 1.1, zorder=3)
        ax.set_title(f"Synthetic dataset {s} (pooled 4 chains)", fontsize=8)
        ax.set_xlabel("|mean shift| from reference  (ref SD units)", fontsize=8); ax.tick_params(labelsize=7)
    axes[0].set_ylabel("pooled SD / reference posterior SD", fontsize=8)
    axes[-1].legend(handles=LEG, fontsize=6.3, frameon=False, loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIGDIR}/fig_emulator_quadrant_scatter_pooled.{ext}",
                    dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    return counts


def caterpillar(SR, nf):
    CATLEG = [Line2D([0], [0], marker="o", ls="", color=C_GP, label="GP (per chain)"),
              Line2D([0], [0], marker="^", ls="", color=C_NN, label="NN (per chain)")]

    def draw(ax, s):
        hw = float(nf.loc[s, "A_ratio_interval_hw"])
        ax.axhspan(1 - hw, 1 + hw, color="0.85", alpha=0.7, zorder=0)      # reference MC floor
        ax.axhline(1, color="0.4", ls="--", lw=0.8)
        for fam, col, dx, mk in [("gp", C_GP, -0.18, "o"), ("nn", C_NN, 0.18, "^")]:
            for ci in range(4):
                ax.scatter(np.arange(31) + dx, SR[fam][s][ci], s=14, marker=mk, color=col,
                           alpha=0.8, edgecolors="none")
        ax.set_yscale("log"); ax.set_ylim(0.02, 200)
        ax.set_title(f"Synthetic dataset {s}", fontsize=9)

    for s in SIMS:
        fig, ax = plt.subplots(figsize=(18 * CM, 7.5 * CM), constrained_layout=True)
        draw(ax, s); ax.set_ylabel("chain SD / reference posterior SD")
        ax.set_xticks(range(31)); ax.set_xticklabels(NAMES, rotation=90, fontsize=6)
        ax.legend(handles=CATLEG, fontsize=7, frameon=False, loc="upper right")
        for ext in ("pdf", "png"):
            fig.savefig(f"{FIGDIR}/fig_emulator_sdratio_caterpillar_bychain_sim{s}.{ext}",
                        dpi=220 if ext == "png" else None, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(18 * CM, 19 * CM), sharex=True, constrained_layout=True)
    for ax, s in zip(axes, SIMS):
        draw(ax, s)
    axes[0].legend(handles=CATLEG, fontsize=7, frameon=False, loc="upper right")
    axes[-1].set_xticks(range(31)); axes[-1].set_xticklabels(NAMES, rotation=90, fontsize=6)
    fig.supylabel("per-chain  (chain SD / reference posterior SD)", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIGDIR}/fig_emulator_sdratio_caterpillar_bychain.{ext}",
                    dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def summary_table(SR, BF):
    rows = []
    for s in SIMS:
        for fam in ("gp", "nn"):
            sr = SR[fam][s]                                  # (4,31)
            mc = np.median(sr, axis=1)                       # per-chain median over params -> (4,)
            bf = float(np.median(BF[fam][s]))
            conv = (CONV[s] and fam == "gp")
            if conv:
                reg = "collapsed, consistent"
            elif np.median(mc) > 3:
                reg = "wandering"
            elif bf > 0.9:
                reg = "collapsed, scattered"
            else:
                reg = "mixed"
            rows.append(dict(
                spec=f"{fam}_{'ratquad' if fam=='gp' else 'nn_tuned'}_sim{s}", sim=s, family=fam,
                converged=conv, sr_perchain_median=float(np.median(mc)),
                sr_chain_min=float(mc.min()), sr_chain_max=float(mc.max()),
                between_frac_median=bf, regime=reg))
    df = pd.DataFrame(rows)
    df.to_csv(f"{NFDIR}/sdratio_perchain_summary.csv", index=False)
    md = ["| run | conv? | per-chain median SD ratio | range across 4 chains | between-chain frac | regime |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['spec']} | {'Y' if r['converged'] else 'N'} | {r['sr_perchain_median']:.3f} "
                  f"| [{r['sr_chain_min']:.3f}, {r['sr_chain_max']:.3f}] | {r['between_frac_median']:.3f} "
                  f"| {r['regime']} |")
    open(f"{NFDIR}/sdratio_perchain_summary.md", "w").write("\n".join(md) + "\n")
    return df, "\n".join(md)


def main():
    os.makedirs(FIGDIR, exist_ok=True); os.makedirs(NFDIR, exist_ok=True)
    nf = pd.read_csv(NULL).set_index("sim")
    for s in SIMS:
        assert abs(float(nf.loc[s, "A_worst_floor"]) - EXPECT_STRIP[s]) < 5e-4
        assert abs(float(nf.loc[s, "A_ratio_interval_hw"]) - EXPECT_BAND[s]) < 5e-4
    MS, SR, BF, POOL = collect()
    counts = quadrant(MS, SR, POOL, nf)
    caterpillar(SR, nf)
    df, md = summary_table(SR, BF)
    print("PER-CHAIN quadrant counts (out of n points/panel):")
    for s in SIMS:
        c = counts[s]
        print(f"  sim{s}: {c['fail']}/{c['n']} failure region; {c['strip']}/{c['n']} x-strip; "
              f"{c['band']}/{c['n']} y-band")
    print("\nSUMMARY TABLE (per-chain, non-converged report per-chain median + range):\n" + md)
    print(f"\nwrote {FIGDIR}/fig_emulator_quadrant_scatter[.pdf/png] (per-chain MAIN),\n"
          f"      {FIGDIR}/fig_emulator_quadrant_scatter_pooled[.pdf/png] (APPENDIX),\n"
          f"      {FIGDIR}/fig_emulator_sdratio_caterpillar_bychain[_sim*] (3 singles + combined),\n"
          f"      {NFDIR}/sdratio_perchain_summary.{{csv,md}}")


if __name__ == "__main__":
    main()
