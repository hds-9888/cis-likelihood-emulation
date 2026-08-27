#!/usr/bin/env python3
"""results-chapter figures (post-switch bc75907 data only): PDF + PNG (300 dpi) plus a companion
plotdata_figN.csv per figure, into results/figures/results_chapter_v2/. read-only w.r.t. source
data; nothing recomputed or retrained.

house style uses triple redundancy so figures read in greyscale: one colour + one marker + one
linestyle per emulator class, consistent across figures. the palette is Okabe-Ito (the reference
colourblind-safe categorical set), and because every class also carries a distinct marker and
linestyle, identity is never colour-alone.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr, gaussian_kde

OUT = "results/figures/results_chapter_v2"
HM = "results/hmer_weekly"
GP = "results/gp_priorbox"
NN = "results/nn_learning_curve"
S2 = "results/stage2_posterior"
SIMS = [74, 58, 2]
SIZES = [500, 1000, 5000, 10000]
LN2 = np.log(2)
CM = 1 / 2.54

# the 7 emulator classes: order, label, colour, marker, linestyle
CLASSES = ["rbf", "matern52", "matern32", "matern12", "ratquad", "nn_tuned", "nn_diversified"]
LABEL = {"rbf": "RBF (sq. exp.)", "matern52": "Matérn 5/2", "matern32": "Matérn 3/2",
         "matern12": "Matérn 1/2", "ratquad": "Rational quad.",
         "nn_tuned": "NN tuned", "nn_diversified": "NN diversified"}
COL = {"rbf": "#0072B2", "matern52": "#56B4E9", "matern32": "#009E73", "matern12": "#CC79A7",
       "ratquad": "#E69F00", "nn_tuned": "#D55E00", "nn_diversified": "#000000"}
MARK = {"rbf": "o", "matern52": "s", "matern32": "^", "matern12": "D",
        "ratquad": "v", "nn_tuned": "P", "nn_diversified": "X"}
LS = {"rbf": (0, ()), "matern52": (0, (4, 1.5)), "matern32": (0, (1, 1)),
      "matern12": (0, (3, 1, 1, 1)), "ratquad": (0, (5, 1, 1, 1, 1, 1)),
      "nn_tuned": (0, (2, 1)), "nn_diversified": (0, (6, 1, 1, 1))}
SIM_LABEL = {74: "sim 74 (richest)", 58: "sim 58 (median)", 2: "sim 2 (sparsest)"}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.dpi": 100})


# each chapter figure lands in its numbered results-section directory (plotdata CSVs stay in OUT)
SECTIONS = {"fig1_prior_nrmse_vs_n": "01_prior_space_accuracy",
            "fig2_posterior_error_by_class": "02_posterior_region_accuracy",
            "fig5_delta_loglik_density": "02_posterior_region_accuracy",
            "fig4_kl_nats": "03_kl_divergence",
            "fig3_ranking_change": "04_ranking_reversal"}


def save(fig, name):
    d = f"results/figures/{SECTIONS[name]}"
    os.makedirs(d, exist_ok=True)
    fig.savefig(f"{d}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{d}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {SECTIONS[name]}/{name}.pdf + .png")


def class_legend_handles():
    return [Line2D([0], [0], color=COL[c], marker=MARK[c], ls=LS[c], lw=1.5,
                   mec="k" if c == "nn_diversified" else COL[c], mew=0.4, ms=7, label=LABEL[c])
            for c in CLASSES]


# data loaders
def load_prior_perdesign():
    """per-design prior-space NRMSE: columns sim, cls, n_train, rep, nrmse."""
    rows = []
    for S in SIMS:
        g = pd.read_csv(f"{GP}/recompute_sim{S}.csv")
        for _, r in g.iterrows():
            rows.append(dict(sim=S, cls=r["kernel"], n_train=int(r["n_train"]),
                             rep=int(r["rep_offset"]), nrmse=float(r["recompute_ext_nrmse_lhs"])))
        n = pd.read_csv(f"{NN}/raw_sim{S}.csv")
        for _, r in n.iterrows():
            rows.append(dict(sim=S, cls=r["model"], n_train=int(r["n_train"]),
                             rep=int(r["rep_offset"]), nrmse=float(r["ext_val_nrmse_lhs"])))
    df = pd.DataFrame(rows)
    assert set(df.cls) == set(CLASSES), set(df.cls) ^ set(CLASSES)
    return df


def load_post_perrep():
    """posterior-region per-design error: sim, cls, rep, post_err (sd_delta/denom), sd_delta."""
    c = pd.read_csv(f"{S2}/../posterior_chi2_table.csv") if not os.path.exists("results/posterior_chi2_table.csv") \
        else pd.read_csv("results/posterior_chi2_table.csv")
    c = c[c.scope == "per_rep"].copy()
    c["cls"] = c["curve"]
    c["rep"] = c["rep"].astype(int)
    out = c[["sim", "cls", "rep", "sd_delta_over_post_denom", "sd_delta"]].rename(
        columns={"sd_delta_over_post_denom": "post_err"})
    assert set(out.cls) == set(CLASSES)
    return out


# figure 1
def fig1():
    df = load_prior_perdesign()
    fig, axes = plt.subplots(1, 3, figsize=(17 * CM, 6.2 * CM), sharey=True)
    plot_rows = []
    for ax, S in zip(axes, SIMS):
        d = df[df.sim == S]
        for c in CLASSES:
            dc = d[d.cls == c]
            meds = []
            for n in SIZES:
                v = dc[dc.n_train == n]["nrmse"].to_numpy()
                ax.scatter([n] * len(v), v, s=12, color=COL[c], marker="o",
                           alpha=0.35, edgecolor="none", zorder=2)
                m = float(np.median(v)); meds.append(m)
                for rep, val in zip(dc[dc.n_train == n]["rep"], v):
                    plot_rows.append(dict(sim=S, cls=c, n_train=n, rep=int(rep), nrmse=val))
            ax.plot(SIZES, meds, color=COL[c], ls="--" if c.startswith("nn") else "-",
                    marker="o", lw=1.6, ms=5,
                    mec="k" if c == "nn_diversified" else COL[c], mew=0.4, zorder=3)
            for n, m in zip(SIZES, meds):
                plot_rows.append(dict(sim=S, cls=c, n_train=n, rep="median", nrmse=m))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(SIZES); ax.set_xticklabels([str(s) for s in SIZES], fontsize=7)
        ax.set_xlabel("training size")
        ax.set_title(f"Synthetic dataset {S}", fontsize=8)
    axes[0].set_ylabel("NRMSE")
    _FULL = {"rbf": "Radial Basis Function", "matern52": "Matérn-5/2", "matern32": "Matérn-3/2",
             "matern12": "Matérn-1/2", "ratquad": "Rational Quadratic",
             "nn_tuned": "Neural Network Ensemble (Tuned)",
             "nn_diversified": "Neural Network Ensemble (Diversified)"}
    _handles = [Line2D([0], [0], color=COL[c], marker="o",
                       ls="--" if c.startswith("nn") else "-", lw=1.5,
                       mec="k" if c == "nn_diversified" else COL[c], mew=0.4, ms=7, label=_FULL[c])
                for c in CLASSES]
    fig.legend(handles=_handles, fontsize=7, frameon=False, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, -0.05))
    save(fig, "fig1_prior_nrmse_vs_n")
    pd.DataFrame(plot_rows).to_csv(f"{OUT}/plotdata_fig1.csv", index=False)


# figure 2
def fig2():
    # presentation-only restyle: data loading, selection and filtering unchanged.
    # transposed — emulator classes on y, error on x — so the long category names
    # are read horizontally once (left panel) instead of rotated and repeated.
    from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter
    post = load_post_perrep()
    YLAB = {"rbf": "Radial Basis Function", "matern52": "Matérn-5/2",
            "matern32": "Matérn-3/2", "matern12": "Matérn-1/2",
            "ratquad": "Rational Quadratic",
            "nn_tuned": "Neural Network Ensemble (Tuned)",
            "nn_diversified": "Neural Network Ensemble (Diversified)"}
    DARK = "#1a1a1a"
    GAP = 0.7                                     # gap between the 5 GPs and the 2 NN ensembles
    yvis = [i + (GAP if i >= 5 else 0) for i in range(len(CLASSES))]   # 0..4, 5.7, 6.7
    fig, axes = plt.subplots(1, 3, figsize=(17 * CM, 7.0 * CM), sharey=True, sharex=True,
                             constrained_layout=True)
    rng = np.random.default_rng(0)
    rows = []
    for ax, S in zip(axes, SIMS):
        d = post[post.sim == S]
        OFFS = np.array([-0.24, -0.12, 0.0, 0.12, 0.24])   # fixed vertical offsets (reproducible)
        for c, y in zip(CLASSES, yvis):
            v = d[d.cls == c]["post_err"].to_numpy()
            ax.scatter(v, y + OFFS[:len(v)], s=8, facecolors="none",                    # 5 designs
                       edgecolors="#8a8a8a", linewidths=0.5, zorder=2)
            med = float(np.median(v))
            ax.scatter([med], [y], s=8, color="#111111", edgecolors="none", zorder=3)   # median
            rows.append(dict(sim=S, cls=c, post_err_median=med,
                             post_err_min=float(v.min()), post_err_max=float(v.max())))
            for rep_val in v:
                rows.append(dict(sim=S, cls=c, post_err_median="", post_err_min="",
                                 post_err_max="", post_err_point=rep_val))
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10.0))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10))))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"Synthetic dataset {S}", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)     # left spine kept (solid), separate from the ref line
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(0.5, 100)                    # shared; solid spine at 0.5, dashed ref at 1 separate
    axes[0].set_ylim(min(yvis) - 0.7, max(yvis) + 0.7)
    axes[0].invert_yaxis()                        # RBF at top, order as listed
    axes[0].set_yticks(yvis)
    axes[0].set_yticklabels([YLAB[c] for c in CLASSES], fontsize=7)
    fig.supxlabel("Emulator error across the posterior relative to the range of the true log likelihood",
                  fontsize=9)
    save(fig, "fig2_posterior_error_by_class")
    pd.DataFrame(rows).to_csv(f"{OUT}/plotdata_fig2.csv", index=False)


# figure 3
def fig3():
    prior = load_prior_perdesign()
    prior10 = prior[prior.n_train == 10000][["sim", "cls", "rep", "nrmse"]]
    post = load_post_perrep()[["sim", "cls", "rep", "post_err"]]
    m = prior10.merge(post, on=["sim", "cls", "rep"], how="inner")
    assert len(m) == 105, len(m)
    fig, axes = plt.subplots(1, 3, figsize=(17 * CM, 6.8 * CM), constrained_layout=True)
    rows = []
    for ax, S in zip(axes, SIMS):
        d = m[m.sim == S]
        for c in CLASSES:
            dc = d[d.cls == c]
            ax.scatter(dc.nrmse, dc.post_err, s=26, color=COL[c], marker=MARK[c],
                       edgecolor="k" if c == "nn_diversified" else "none", linewidth=0.4,
                       alpha=0.85, zorder=3)
        rho, p = spearmanr(d.nrmse, d.post_err)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.text(0.03, 0.97, SIM_LABEL[S], transform=ax.transAxes, fontsize=8, va="top")
        ax.text(0.97, 0.05, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes,
                fontsize=8, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", lw=0.6))
        for _, r in d.iterrows():
            rows.append(dict(sim=S, cls=r.cls, rep=int(r.rep), prior_nrmse=r.nrmse,
                             post_err=r.post_err))
        rows.append(dict(sim=S, cls="__spearman__", rep="", prior_nrmse=rho, post_err=p))
    axes[0].set_ylabel("posterior error\nSD(ΔlogL) / logL range (log)")
    fig.supxlabel("prior-space NRMSE at $n$=10000 (log)", fontsize=9)
    fig.legend(handles=class_legend_handles(), fontsize=6.6, frameon=False, ncol=4,
               loc="outside upper center")
    save(fig, "fig3_ranking_change")
    pd.DataFrame(rows).to_csv(f"{OUT}/plotdata_fig3.csv", index=False)


# figure 4
def fig4():
    # presentation-only restyle to match fig2 (transposed; same marker treatment).
    # KL (bits) = 0.5 * sd_delta^2 / ln2, from posterior_chi2_table per_rep sd_delta. unchanged.
    from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter, FixedLocator
    post = load_post_perrep()
    post["kl_nats"] = 0.5 * post["sd_delta"] ** 2                # nats (= bits x ln2); threshold = 1 nat
    YLAB = {"rbf": "Radial Basis Function", "matern52": "Matérn-5/2",
            "matern32": "Matérn-3/2", "matern12": "Matérn-1/2",
            "ratquad": "Rational Quadratic",
            "nn_tuned": "Neural Network Ensemble (Tuned)",
            "nn_diversified": "Neural Network Ensemble (Diversified)"}
    GAP = 0.7
    yvis = [i + (GAP if i >= 5 else 0) for i in range(len(CLASSES))]
    OFFS = np.array([-0.24, -0.12, 0.0, 0.12, 0.24])
    THR = 1.0                                     # Bevins et al. threshold = 1 nat
    fig, axes = plt.subplots(1, 3, figsize=(17 * CM, 7.0 * CM), sharey=True, sharex=True,
                             constrained_layout=True)
    rows = []
    for ax, S in zip(axes, SIMS):
        d = post[post.sim == S]
        for c, y in zip(CLASSES, yvis):
            v = d[d.cls == c]["kl_nats"].to_numpy()
            ax.scatter(v, y + OFFS[:len(v)], s=8, facecolors="none",                    # 5 designs
                       edgecolors="#8a8a8a", linewidths=0.5, zorder=2)
            med = float(np.median(v))
            ax.scatter([med], [y], s=8, color="#111111", edgecolors="none", zorder=3)   # median
            rows.append(dict(cls=c, sim=S, kl_nats_median=med,
                             kl_nats_min=float(v.min()), kl_nats_max=float(v.max())))
        ax.set_xscale("log")
        # plain-number labels at every second decade (1; 100; 10,000 — thousands Sep). four
        # such labels (adding 1,000,000) do not fit a third-width panel without colliding,
        # so the sequence stops at 10^4; the data runs on into the marked-but-unlabelled
        # 10^5 decade. minor tick marks at every decade, unlabelled.
        ax.xaxis.set_major_locator(FixedLocator([1e0, 1e2, 1e4]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(round(x)):,}"))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=20))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"Synthetic dataset {S}", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)     # left spine kept solid
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(0.1, post["kl_nats"].max() * 1.3)   # lower 0.1 -> shaded band a full decade wide
    axes[0].set_ylim(min(yvis) - 0.7, max(yvis) + 0.7)
    axes[0].invert_yaxis()
    axes[0].set_yticks(yvis)
    axes[0].set_yticklabels([YLAB[c] for c in CLASSES], fontsize=7)
    fig.supxlabel("Kullback-Leibler divergence of the emulated posterior from the reference "
                  "posterior (nats)", fontsize=9)
    save(fig, "fig4_kl_nats")
    pd.DataFrame(rows).to_csv(f"{OUT}/plotdata_fig4.csv", index=False)


# figure 5
def parse_preds(fn):
    b = os.path.basename(fn)
    m = re.match(r"(gp|nn)_(.+)_sim(\d+)_rep(\d+)\.csv", b)
    fam, cur, sim, rep = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
    return cur, sim, rep


def fig5():
    # pool the 5 designs per (class,sim) for the density; sims overlaid via linestyle.
    pooled = {}
    for fn in glob.glob(f"{S2}/preds/*.csv"):
        cur, sim, rep = parse_preds(fn)
        d = pd.read_csv(fn)
        delta = (d.pred_loglik - d.target_loglik).to_numpy()
        pooled.setdefault((cur, sim), []).append(delta)
    for k in pooled:
        pooled[k] = np.concatenate(pooled[k])
    gmin = min(v.min() for v in pooled.values())
    gmax = max(v.max() for v in pooled.values())
    grid = np.linspace(gmin, gmax, 512)
    sim_ls = {74: (0, ()), 58: (0, (4, 1.5)), 2: (0, (1, 1))}
    fig, axes = plt.subplots(2, 4, figsize=(18 * CM, 9 * CM), sharex=True, constrained_layout=True)
    axes = axes.ravel()
    rows = []
    for ax, c in zip(axes, CLASSES):
        for S in SIMS:
            v = pooled[(c, S)]
            kde = gaussian_kde(v)
            dens = kde(grid)
            ax.plot(grid, dens, color=COL[c], ls=sim_ls[S], lw=1.3)
            for gx, gy in zip(grid, dens):
                rows.append(dict(cls=c, sim=S, delta=gx, density=gy))
        ax.axvline(0, color="k", lw=1.0, zorder=1)
        ax.text(0.03, 0.92, LABEL[c], transform=ax.transAxes, fontsize=7.5, va="top",
                color=COL[c], fontweight="bold")
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
    axes[-1].axis("off")
    for i in (0, 1, 2):                       # top row cols 1-3: x labels hidden (shared)
        axes[i].tick_params(labelbottom=False)
    # col 4 bottom is axes[3] (axes[7] is the legend panel), so it keeps its tick labels
    axes[0].set_ylabel("density"); axes[4].set_ylabel("density")
    fig.supxlabel("Δ log L = pred − target  (nats)", fontsize=9)
    sim_leg = [Line2D([0], [0], color="0.2", ls=sim_ls[S], lw=1.5, label=SIM_LABEL[S]) for S in SIMS]
    axes[7].legend(handles=sim_leg, fontsize=8, frameon=False, loc="center", title="dataset")
    save(fig, "fig5_delta_loglik_density")
    pd.DataFrame(rows).to_csv(f"{OUT}/plotdata_fig5.csv", index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print("FIG 1"); fig1()
    print("FIG 2"); fig2()
    print("FIG 3"); fig3()
    print("FIG 4"); fig4()
    print("FIG 5"); fig5()
    print("done")
