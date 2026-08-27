#!/usr/bin/env python3
"""history-matching results figures from data on disk (PNG 300 dpi + SVG each), into
results/figures/. read-only w.r.t. results except the figures and captions.

palette: Okabe-Ito (colourblind-safe), one colour per sim, consistent across figures. the lattice
grid data is reconstructed by make_hm_figs_grid.R (verified bit-faithful against the stored NROY
counts) and never regenerated here. figures cover the constraint summary, the per-sim
NROY-structure lattices, discrepancy sensitivity, emulator validation, and the stopping criterion.

usage:
  python make_hm_figs.py <scratch_dir>          # full run
  python make_hm_figs.py <scratch_dir> cmp      # render the sim74 linear-vs-log comparison, then exit
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm, Normalize
from scipy.stats import binned_statistic_2d, norm

SCRATCH = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "full"
FIGDIR = "results/figures/07_history_matching"
HM = "results/hmer_weekly"
VS = "results/version_switch"
SIMS = [74, 58, 2]
CUTOFF = 3
NBINS = 20
OD_SCALE = "log"    # optical-depth colour scale for the lattices; chosen after cmp (see reply/caption)
# Okabe-Ito, one per sim
COL = {74: "#0072B2", 58: "#E69F00", 2: "#009E73"}   # blue / orange / bluish-green
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "figure.dpi": 100})
CM = 1 / 2.54
CAP = []   # (title, text, source) accumulated for captions.md


def save(fig, name, outdir=FIGDIR):
    fig.savefig(f"{outdir}/{name}.png", dpi=300, bbox_inches="tight")
    if outdir == FIGDIR:
        fig.savefig(f"{outdir}/{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png" + (" + .svg" if outdir == FIGDIR else " (cmp)"))


def truth_vec(S, pnames):
    """sim_params.json truth in the emulator's mangled-name order (list indexed by sim id)."""
    t = json.load(open("data/sim_params.json"))[S]
    vals = (list(t["pi"]) + list(t["i0"]) + list(t["matrix_modifiers"])
            + list(t["psir"]) + list(t["beta"]) + list(t["theta"]))
    assert len(vals) == 31 == len(pnames)
    return np.array(vals, float)


def pretty(p):
    m = re.match(r"pi\.(\d+)\.", p); q = re.match(r"beta\.(\d+)\.", p)
    if m: return f"pi[{m.group(1)}]"
    if q: return f"beta[{q.group(1)}]"
    return p


def param_ranking(S):
    """NROY marginal range / prior-box range, per parameter (smaller = more constrained)."""
    rng = pd.read_csv(f"{SCRATCH}/ranges_sim{S}.csv")          # param, lo, hi (wave-1 box)
    surv = pd.read_csv(f"{HM}/nroy_wave1_sim{S}_gated.csv")    # survivors, mangled names
    surv.columns = [c.replace('"', "") for c in surv.columns]
    pnames = list(rng["param"])
    box = dict(zip(rng.param, rng.hi - rng.lo))
    frac = {p: (surv[p].max() - surv[p].min()) / box[p] for p in pnames}
    order = sorted(pnames, key=lambda p: frac[p])
    return order, frac, rng


def i0_optical_depth(S):
    """1-D optical depth (prop. I<=3) of i0 over its wave-1 prior box, per sim."""
    grid = pd.read_csv(f"{SCRATCH}/grid_sim{S}.csv")
    imp = grid["imp"].to_numpy(); nroy = imp <= CUTOFF
    rng = pd.read_csv(f"{SCRATCH}/ranges_sim{S}.csv").set_index("param")
    lo, hi = rng.loc["i0", "lo"], rng.loc["i0", "hi"]
    edges = np.linspace(lo, hi, NBINS + 1)
    cnt, _ = np.histogram(grid["i0"], bins=edges)
    nin, _ = np.histogram(grid["i0"][nroy], bins=edges)
    od = np.divide(nin, cnt, out=np.zeros_like(nin, float), where=cnt > 0)
    tv = dict(zip(list(rng.index), truth_vec(S, list(rng.index))))
    return edges, od, (lo, hi), tv["i0"]


# figure 1 (main): constraint summary
def fig1_constraint_summary():
    fig = plt.figure(figsize=(16 * CM, 7.2 * CM), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])
    # (a) i0 1-D optical depth as three stacked panels, one per sim, each with its own
    #     y-scale (sim74's NROY is 2.3% of the box in a boundary spike; a shared/linear
    #     y-scale renders it as a flat zero line — see i0_boundary_check.md). shared i0 x.
    gsa = gs[0, 0].subgridspec(3, 1, hspace=0.18)
    axAs = [fig.add_subplot(gsa[r, 0]) for r in range(3)]
    box = None
    for a, S in zip(axAs, SIMS):
        edges, od, (lo, hi), t_i0 = i0_optical_depth(S)
        box = (lo, hi)
        cen = (edges[:-1] + edges[1:]) / 2
        a.step(cen, od, where="mid", color=COL[S], lw=1.3)
        a.fill_between(cen, od, step="mid", color=COL[S], alpha=0.25)
        a.axvline(t_i0, color="k", ls=":", lw=1.1)
        a.set_xlim(*box); a.set_ylim(0, max(od.max() * 1.30, 1e-3))
        a.text(0.02, 0.78, f"sim {S}  (max {od.max():.2f})", transform=a.transAxes,
               fontsize=7, color=COL[S], fontweight="bold")
        a.set_yticks([0, round(od.max(), 2)])
        a.tick_params(labelsize=7)
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    axAs[0].set_title("(a) i0 optical depth, own y-scale (dotted = true i0)", fontsize=8.5)
    for a in axAs[:-1]:
        a.tick_params(labelbottom=False)
    axAs[-1].set_xlabel("i0  (log initial infections)")
    axAs[1].set_ylabel("1-D optical depth (prop. I ≤ 3)", fontsize=8)
    # (b) constraint ranking: NROY marginal / box, all 31 params, ordered by sim74
    axB = fig.add_subplot(gs[0, 1])
    order74, _, _ = param_ranking(74)
    fracs = {S: param_ranking(S)[1] for S in SIMS}
    x = np.arange(len(order74))
    i0_stats = {}
    for S in SIMS:
        y = [fracs[S][p] for p in order74]
        axB.scatter(x, y, s=14, color=COL[S], alpha=0.85, edgecolor="none", label=f"sim {S}")
        others = [fracs[S][p] for p in order74 if p != "i0"]
        i0_stats[S] = (fracs[S]["i0"], float(np.median(others)))
    axB.axhline(1.0, color="grey", ls="--", lw=0.8)
    axB.annotate("i0", xy=(0, fracs[74]["i0"]), xytext=(2.2, 0.32), fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
    axB.set_xlabel("parameter rank (sim 74 order)")
    axB.set_ylabel("NROY marginal / prior-box range")
    axB.set_ylim(0, 1.08)
    axB.set_title("(b) constraint ranking of all 31 parameters", fontsize=8.5)
    axB.legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("What the 126 weekly prevalence targets constrain", fontsize=10)
    save(fig, "fig1_constraint_summary")
    stat_txt = "; ".join(
        f"sim {S}: i0 = {i0_stats[S][0]:.3f} vs median {i0_stats[S][1]:.3f} across the other 30"
        for S in SIMS)
    CAP.append(("Figure 1 — what the targets constrain (main text)",
        ("The 126 weekly prevalence targets constrain essentially one of the 31 parameters, the "
         "initial-infections level i0. (a) The 1-D optical depth (proportion of grid points with "
         "implausibility ≤ 3) of i0 over its prior box, shown as three stacked panels — one per "
         "sim, each with its OWN y-scale (dotted line = true i0). A stacked own-scale layout is "
         "used rather than a single shared axis because sim 74's NROY is only 2.3 % of the box, "
         "concentrated in a boundary spike (peak optical depth 0.37): on a shared linear axis it "
         "collapses to a flat line at zero and reads as 'missing', inverting the message that "
         "sim 74 is the MOST constrained case. The own-scale panels also expose the "
         "informativeness gradient as a shape progression — sim 2 high and nearly flat (weakly "
         "constrained), sim 58 a broad hump, sim 74 a spike pressed against the upper i0 box edge "
         "(see i0_boundary_check.md). (b) For every parameter, the NROY marginal range as a "
         "fraction of the prior-box range (smaller = more constrained), the three sims overlaid "
         "and ordered by sim 74's ranking. i0 is the sole outlier below the near-unity cluster: "
         + stat_txt + ". The reduction is dramatic for the data-rich sim 74 (i0 retains one-tenth "
         "of its box) and milder for sims 58 and 2, but i0 is the single most-constrained "
         "parameter in all three. This is the substantive result the sixty appendix lattice "
         "panels convey in one figure."),
        "reconstructed 50,000-point grid (make_hm_figs_grid.R) + nroy_wave1_sim{74,58,2}_gated.csv"))


# appendix: NROY lattices
def fig_lattice(S, name, od_scale=OD_SCALE, outdir=FIGDIR):
    grid = pd.read_csv(f"{SCRATCH}/grid_sim{S}.csv")
    imp = grid["imp"].to_numpy()
    order, frac, rng = param_ranking(S)
    top = order[:5]
    pnames = list(rng["param"]); lo = dict(zip(rng.param, rng.lo)); hi = dict(zip(rng.param, rng.hi))
    tv = dict(zip(pnames, truth_vec(S, pnames)))
    k = len(top)
    nroy = imp <= CUTOFF

    # pass 1: compute every panel's array + collect per-sim scale ranges
    cache = {}
    od_vals, mi_vals, diag_max = [], [], 0.0
    for i, pi_ in enumerate(top):
        for j, pj in enumerate(top):
            xe = np.linspace(lo[pj], hi[pj], NBINS + 1); ye = np.linspace(lo[pi_], hi[pi_], NBINS + 1)
            if i == j:
                cnt, _ = np.histogram(grid[pi_], bins=xe)
                nin, _ = np.histogram(grid[pi_][nroy], bins=xe)
                od = np.divide(nin, cnt, out=np.zeros_like(nin, float), where=cnt > 0)
                cache[(i, j)] = ("diag", xe, od)
                diag_max = max(diag_max, od.max())
            elif i > j:
                st, _, _, _ = binned_statistic_2d(grid[pj], grid[pi_], np.minimum(imp, 6),
                                                  statistic="min", bins=[xe, ye])
                cache[(i, j)] = ("lower", xe, ye, st)
                mi_vals.append(st[np.isfinite(st)])
            else:
                cnt, _, _, _ = binned_statistic_2d(grid[pj], grid[pi_], imp, statistic="count", bins=[xe, ye])
                nin, _, _, _ = binned_statistic_2d(grid[pj][nroy], grid[pi_][nroy], imp[nroy],
                                                   statistic="count", bins=[xe, ye])
                od2 = np.divide(nin, cnt, out=np.zeros_like(nin, float), where=cnt > 0)
                cache[(i, j)] = ("upper", xe, ye, od2)
                od_vals.append(od2.ravel())

    mi_all = np.concatenate(mi_vals)
    mi_min = float(np.nanmin(mi_all)); mi_max = float(min(6.0, np.nanpercentile(mi_all, 99)))
    if mi_max <= mi_min: mi_max = float(np.nanmax(mi_all))
    od_all = np.concatenate(od_vals)
    od_max = float(np.nanmax(od_all))
    od_pos = od_all[od_all > 0]
    od_floor = float(np.nanpercentile(od_pos, 1)) if od_pos.size else 1e-3
    od_floor = max(od_floor, od_max / 500)          # keep the log range bounded

    mi_norm = Normalize(vmin=mi_min, vmax=mi_max)
    if od_scale == "log":
        od_norm = LogNorm(vmin=od_floor, vmax=max(od_max, od_floor * 1.01))
    else:
        od_norm = Normalize(vmin=0.0, vmax=od_max)
    mag = plt.cm.magma.copy(); mag.set_bad("#000004"); mag.set_under("#000004")

    # pass 2: plot
    fig, ax = plt.subplots(k, k, figsize=(16 * CM, 16 * CM))
    pm = pm2 = None
    for i, pi_ in enumerate(top):
        for j, pj in enumerate(top):
            a = ax[i, j]; ent = cache[(i, j)]
            if ent[0] == "diag":
                _, xe, od = ent
                a.bar((xe[:-1] + xe[1:]) / 2, od, width=(xe[1] - xe[0]) * 0.95,
                      color=COL[S], alpha=0.85, linewidth=0)
                a.axvline(tv[pi_], color="k", lw=1.2, ls=(0, (4, 2)))
                a.set_ylim(0, diag_max * 1.08)
            elif ent[0] == "lower":
                _, xe, ye, st = ent
                pm = a.pcolormesh(xe, ye, st.T, cmap="viridis_r", norm=mi_norm)
                a.plot(tv[pj], tv[pi_], marker="*", ms=9, mfc="white", mec="k", mew=0.8)
            else:
                _, xe, ye, od2 = ent
                masked = np.ma.masked_less_equal(od2, 0) if od_scale == "log" else od2
                pm2 = a.pcolormesh(xe, ye, masked.T, cmap=mag, norm=od_norm)
                a.plot(tv[pj], tv[pi_], marker="*", ms=9, mfc="white", mec="k", mew=0.8)
            a.set_xticks([]); a.set_yticks([])
            if i == k - 1: a.set_xlabel(pretty(pj), fontsize=8)
            if j == 0: a.set_ylabel(pretty(pi_) if i != 0 else "1D optical depth", fontsize=8)
    cax1 = fig.add_axes([1.00, 0.55, 0.02, 0.33]); cb1 = fig.colorbar(pm, cax=cax1)
    cb1.set_label(f"min. implausibility (lower); range [{mi_min:.2f}, {mi_max:.2f}]", fontsize=7.5)
    cax2 = fig.add_axes([1.00, 0.12, 0.02, 0.33]); cb2 = fig.colorbar(pm2, cax=cax2)
    cb2.set_label(f"optical depth (upper, {od_scale}); max {od_max:.3f}", fontsize=7.5)
    fig.legend([Line2D([0], [0], marker="*", ls="", mfc="white", mec="k", ms=9)],
               ["true θ"], loc="upper right", bbox_to_anchor=(0.99, 1.02), frameon=False, fontsize=8)
    fig.suptitle(f"NROY structure, sim {S} — five most-constrained of 31 parameters",
                 fontsize=10, y=1.01)
    save(fig, name, outdir=outdir)
    if outdir == FIGDIR:
        apx = (re.search(r"fig(A\d)", name) or [None, "A"])[1]
        CAP.append((f"Figure {apx} — NROY structure, sim {S}",
            (f"Lattice over the five most-constrained of the 31 parameters, following hmer's "
             f"plot_lattice convention on a {NBINS}×{NBINS} bin grid: lower triangle = minimum "
             f"implausibility per 2-D bin (viridis, reversed; capped at 6); upper triangle = "
             f"optical depth, the proportion of grid points in the bin with implausibility ≤ 3 "
             f"(magma); diagonal = the 1-D optical depth for that parameter (bars in the sim "
             f"colour). The white star marks the true parameter value on every panel. "
             f"**Colour scales are per-sim, not shared across the three lattices:** here the "
             f"optical depth uses a {od_scale} scale from its floor to the observed maximum "
             f"{od_max:.3f}, and the minimum-implausibility scale spans the observed "
             f"[{mi_min:.2f}, {mi_max:.2f}]; the diagonal bars are scaled to the observed 1-D "
             f"maximum {diag_max:.3f}. Do not read the three lattices as being on one ruler. "
             f"The full 31-parameter lattice (465 pairs) is not shown for legibility. "
             f"Parameters: {', '.join(pretty(p) for p in top)}."),
            f"reconstructed 50,000-point grid (make_hm_figs_grid.R, verified vs "
            f"nroy_truth_check_sim{S}_gated.csv) + nroy_wave1_sim{S}_gated.csv"))
    return od_max, mi_min, mi_max, diag_max


# figure 2: discrepancy sensitivity
def fig2_disc():
    z = pd.read_csv(f"{VS}/disc_sweep/disc_sweep_zero.csv")
    extra = pd.concat([pd.read_csv(f"{VS}/disc_sweep/disc_sweep_sim{S}.csv") for S in SIMS])
    keep = ["sim", "F_REL", "C0_ABS", "nroy_frac", "truth_imp"]
    comb = pd.concat([z[keep], extra[keep]]).drop_duplicates(["sim", "F_REL", "C0_ABS"]).reset_index(drop=True)
    settings = comb[["F_REL", "C0_ABS"]].drop_duplicates().sort_values(["F_REL", "C0_ABS"])
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16 * CM, 8.8 * CM))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.9, bottom=0.30, wspace=0.28)
    for S in SIMS:
        d = comb[comb.sim == S]
        main = d[d.C0_ABS == 0.002].sort_values("F_REL")
        axL.plot(main.F_REL, main.nroy_frac, "-o", color=COL[S], ms=4, label=f"sim {S}")
        axR.plot(main.F_REL, main.truth_imp, "-o", color=COL[S], ms=4, label=f"sim {S}")
        for c0, mk in [(0.0, "s"), (0.001, "^")]:
            o = d[d.C0_ABS == c0]
            axL.plot(o.F_REL, o.nroy_frac, mk, color=COL[S], mfc="none", ms=6)
            axR.plot(o.F_REL, o.truth_imp, mk, color=COL[S], mfc="none", ms=6)
    for a in (axL, axR):
        a.axvline(0.10, color="grey", ls=":", lw=1)
        a.set_xlabel("relative discrepancy  f")
    axL.set_yscale("log"); axL.set_ylabel("NROY fraction of the 50,000-point grid")
    axR.axhline(3, color="k", ls="--", lw=1)
    axR.set_ylabel("implausibility at the truth")
    axR.annotate("sim 74 crosses 3\nat f ≈ 0.084", xy=(0.084, 3), xytext=(0.108, 4.4),
                 fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.8))
    # production marker: vertical label in the gap between sim74 and sim58 lines (left panel)
    axL.text(0.098, 0.16, "production f = 0.10", rotation=90, va="center", ha="right",
             fontsize=7, color="grey")
    # legend + formula below the panels, clear of all data
    hs = [Line2D([0], [0], color=COL[S], marker="o", label=f"sim {S}") for S in SIMS]
    hs += [Line2D([0], [0], color="k", ls="-", marker="o", mfc="k", label="c₀=0.002 (production floor)"),
           Line2D([0], [0], color="k", ls="", marker="s", mfc="none", label="c₀=0"),
           Line2D([0], [0], color="k", ls="", marker="^", mfc="none", label="c₀=0.001")]
    fig.legend(handles=hs, fontsize=7, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.085), ncol=3)
    fig.text(0.5, 0.015, "discrepancy budget:  σ_model = √((f·val)² + c₀²)",
             ha="center", fontsize=7.5, color="grey")
    fig.suptitle("Discrepancy-budget sensitivity", fontsize=10)
    save(fig, "fig2_discrepancy_sensitivity")
    tbl = "\n".join(f"| {r.F_REL:g} | {r.C0_ABS:g} |" for _, r in settings.iterrows())
    CAP.append(("Figure 2 — discrepancy sensitivity",
        ("NROY fraction of the grid (left, log y-scale — it spans >2 orders of magnitude across f) "
         "and implausibility at the true parameter (right) versus the relative discrepancy f, one "
         "line per sim. The discrepancy budget is σ_model = √((f·val)² + c₀²) (given as a footnote "
         "on the figure). Solid lines with filled circles are the production absolute floor "
         "c₀ = 0.002; open squares (c₀ = 0) and open triangles (c₀ = 0.001) are shown as distinct "
         "markers, not merged into the lines. Dotted vertical line: production f = 0.10. Dashed "
         "horizontal line: cutoff 3. sim 74's truth crosses the cutoff at f ≈ 0.084. The legend is "
         "placed below the panels so it does not obscure sim 58's c₀=0 markers (implausibility "
         "≈ 6.8), which are the catastrophic zero-discrepancy exclusions. 10 distinct (f, c₀) "
         "settings:\n\n| f | c₀ (m) |\n|---|---|\n" + tbl),
        "results/version_switch/disc_sweep/disc_sweep_zero.csv + disc_sweep_sim{74,58,2}.csv"))


# figure 3: emulator validation
def fig3_validation():
    fig, ax = plt.subplots(1, 3, figsize=(16 * CM, 7.2 * CM), constrained_layout=True)
    # (a) held-out R2 violins
    r2 = [pd.read_csv(f"{HM}/valdiag_sim{S}.csv")["holdout_r2"].dropna().to_numpy() for S in SIMS]
    vp = ax[0].violinplot(r2, showmedians=True, showextrema=False)
    for b, S in zip(vp["bodies"], SIMS): b.set_facecolor(COL[S]); b.set_alpha(0.7)
    vp["cmedians"].set_color("k")
    ax[0].set_xticks([1, 2, 3]); ax[0].set_xticklabels([f"sim {S}" for S in SIMS])
    ax[0].set_ylabel("held-out R² (126 targets)"); ax[0].set_title("(a) held-out R²", fontsize=9)
    # (b) type I / II — log scale (unchanged)
    ti, tii = [], []
    for S in SIMS:
        s = pd.read_csv(f"{VS}/stderr_summary_sim{S}.csv")
        tot = s.n_val.sum()
        ti.append(s.n_typeI.sum() / tot); tii.append(s.n_typeII.sum() / tot)
    x = np.arange(3); w = 0.35
    ax[1].bar(x - w/2, np.array(ti)*100, w, color=[COL[S] for S in SIMS], hatch="//////", edgecolor="k", lw=0.4, label="Type I")
    ax[1].bar(x + w/2, np.array(tii)*100, w, color=[COL[S] for S in SIMS], edgecolor="k", lw=0.4, label="Type II")
    ax[1].set_yscale("log")
    for xi, (a_, b_) in enumerate(zip(ti, tii)):
        ax[1].text(xi - w/2, a_*100, f"{a_*100:.2f}", ha="center", va="bottom", fontsize=6)
        ax[1].text(xi + w/2, b_*100, f"{b_*100:.1f}", ha="center", va="bottom", fontsize=6)
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"sim {S}" for S in SIMS])
    ax[1].set_ylabel("misclassification rate (%, log)")
    ax[1].set_title("(b) Type I vs Type II", fontsize=9)
    ax[1].legend(fontsize=7, frameon=False)
    # (c) pooled U with N(0,1); inset for the tails where the sims differ
    fr = {}
    xs = np.linspace(-6, 6, 400)
    tails = {}
    for S in SIMS:
        U = pd.read_csv(f"{VS}/standardised_errors_sim{S}.csv")["U"].to_numpy()
        fr[S] = (np.mean(np.abs(U) < 1), np.mean(np.abs(U) > 3))
        h, e = np.histogram(np.clip(U, -6, 6), bins=120, density=True)
        cen = (e[:-1] + e[1:]) / 2
        ax[2].plot(cen, h, color=COL[S], lw=1.1, label=f"sim {S}")
        tails[S] = (cen, h)
    ax[2].plot(xs, norm.pdf(xs), "k--", lw=1, label="N(0,1)")
    for v in (-3, 3): ax[2].axvline(v, color="grey", ls=":", lw=0.8)
    ax[2].set_xlabel("standardised error  U"); ax[2].set_ylabel("density")
    ax[2].set_title("(c) standardised errors U", fontsize=9)
    ax[2].legend(fontsize=7, frameon=False, loc="upper left")   # upper-left is empty; inset is upper-right
    # inset: right tail |U|>3 on log-y (curves separate here)
    axin = ax[2].inset_axes([0.60, 0.42, 0.38, 0.48])
    for S in SIMS:
        cen, h = tails[S]; m = cen >= 3
        axin.plot(cen[m], h[m], color=COL[S], lw=1.0)
    axin.plot(xs[xs >= 3], norm.pdf(xs[xs >= 3]), "k--", lw=0.8)
    axin.set_yscale("log"); axin.set_xlim(3, 6); axin.set_title("tail U>3 (log y)", fontsize=6)
    axin.tick_params(labelsize=5)
    fig.suptitle("Emulator validation (held-out fold, 126 weekly targets per sim)", fontsize=10)
    save(fig, "fig3_emulator_validation")
    frtxt = "; ".join(f"sim {S}: |U|<1 = {fr[S][0]:.3f} (Gaussian 0.683), |U|>3 = {fr[S][1]:.4f} (Gaussian 0.0027)" for S in SIMS)
    CAP.append(("Figure 3 — emulator validation",
        ("(a) Held-out R² across the 126 weekly targets, one violin per sim (white bar = median). "
         "(b) Misclassification vs the simulator's own implausibility, per sim: Type I (emulator "
         "excludes, simulator retains; hatched) and Type II (emulator retains, simulator excludes). "
         "A log y-axis with annotated values is used because Type I (≈0.1–0.2 %) and Type II "
         "(≈15–40 %) differ by two orders of magnitude. (c) Distribution of standardised prediction "
         "errors U pooled across targets, one line per sim, with the standard-normal density "
         "(dashed) for reference; dotted lines mark |U| = 3. In the bulk the three sims are almost "
         "coincident, so an inset shows the right tail U > 3 on a log y-axis, where they separate. "
         "The shape is leptokurtic — excess mass at |U| < 1 and heavier tails than Gaussian: "
         + frtxt + "."),
        "valdiag_sim{S}.csv (a); stderr_summary_sim{S}.csv (b); standardised_errors_sim{S}.csv (c)"))


# figure 4: stopping criterion
def fig4_stopping():
    u = pd.read_csv(f"{VS}/u_sigma_by_target.csv")
    u["rho"] = u["ratio_usigma_sigmatarget"]
    u["week"] = u.target.str.extract(r"prev_w(\d+)_s\d+").astype(int)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16 * CM, 6.5 * CM), constrained_layout=True)
    data = [u[u.sim == S]["rho"].to_numpy() for S in SIMS]
    vp = axL.violinplot(data, showmedians=True, showextrema=False)
    for b, S in zip(vp["bodies"], SIMS): b.set_facecolor(COL[S]); b.set_alpha(0.7)
    vp["cmedians"].set_color("k")
    axL.axhline(1, color="k", ls="--", lw=1)
    axL.set_yscale("log"); axL.set_xticks([1, 2, 3]); axL.set_xticklabels([f"sim {S}" for S in SIMS])
    axL.set_ylabel("ρ = u_sigma / σ_target  (log)"); axL.set_title("(a) distribution of ρ", fontsize=9)
    med = {}; above = {}
    for xi, S in enumerate(SIMS, 1):
        d = u[u.sim == S]["rho"]; med[S] = d.median(); above[S] = int((d > 1).sum())
        axL.text(xi, d.max()*1.05, f"med {med[S]:.2f}\n>1: {above[S]}/126", ha="center", fontsize=6)
    # early vs late week medians (reportable finding)
    ewk, lwk = {}, {}
    for S in SIMS:
        d = u[u.sim == S]
        ewk[S] = float(d[d.week <= 5]["rho"].median()); lwk[S] = float(d[d.week >= 15]["rho"].median())
    for S in SIMS:
        d = u[u.sim == S]
        axR.scatter(d.week, d.rho, s=10, color=COL[S], alpha=0.55, edgecolor="none", label=f"sim {S}")
    axR.axhline(1, color="k", ls="--", lw=1)
    axR.set_yscale("log"); axR.set_xlabel("week index (0–20)"); axR.set_ylabel("ρ (log)")
    axR.set_title("(b) ρ by week index", fontsize=9); axR.legend(fontsize=7, frameon=False)
    fig.suptitle("Iskauskas stopping ratio ρ = u_sigma / σ_target (126 targets per sim)", fontsize=10)
    save(fig, "fig4_stopping_criterion")
    wktxt = "; ".join(f"sim {S}: {ewk[S]:.2f} (weeks 0–5) → {lwk[S]:.2f} (weeks 15–20)" for S in SIMS)
    CAP.append(("Figure 4 — stopping criterion",
        ("(a) Distribution of ρ = u_sigma / σ_target across the 126 weekly targets, one violin per "
         "sim (log y-axis; dashed line ρ = 1). Medians and the count with ρ > 1: "
         + "; ".join(f"sim {S}: median {med[S]:.2f}, {above[S]}/126 above 1" for S in SIMS) + ". "
         "(b) ρ against the target's week index (0–20). ρ rises monotonically with week: emulator "
         "uncertainty is subdominant early (ρ < 1) and dominant late (ρ ≫ 1). Median ρ, early → "
         "late: " + wktxt + ". The low-prevalence early weeks — where sim 58's zero-discrepancy "
         "exclusions occurred — are where ρ is smallest, i.e. the emulator is most trusted there."),
        "results/version_switch/u_sigma_by_target.csv"))


if __name__ == "__main__":
    os.makedirs(FIGDIR, exist_ok=True)
    if MODE == "cmp":
        print("optical-depth scale comparison for sim 74 -> scratch")
        fig_lattice(74, "cmp_sim74_od_linear", od_scale="linear", outdir=SCRATCH)
        fig_lattice(74, "cmp_sim74_od_log", od_scale="log", outdir=SCRATCH)
        sys.exit(0)

    print("FIG 1 (constraint summary, main)"); fig1_constraint_summary()
    print("APPENDIX lattices")
    fig_lattice(74, "figA1_nroy_structure_sim74")
    fig_lattice(58, "figA2_nroy_structure_sim58")
    fig_lattice(2, "figA3_nroy_structure_sim2")
    print("FIG 2"); fig2_disc()
    print("FIG 3"); fig3_validation()
    print("FIG 4"); fig4_stopping()
    # captions.md
    with open(f"{FIGDIR}/captions.md", "w") as f:
        f.write("# History-matching results figures — captions\n\n")
        f.write("Palette: Okabe-Ito (colourblind-safe); per-sim colours consistent across all "
                "figures — sim 74 blue (#0072B2), sim 58 orange (#E69F00), sim 2 bluish-green "
                "(#009E73). British English throughout.\n\n")
        for title, text, src in CAP:
            f.write(f"## {title}\n\n{text}\n\n*Data source: {src}*\n\n")
        f.write("## Parameter-constraint ranking (NROY marginal range / prior-box range)\n\n")
        for S in SIMS:
            order, frac, _ = param_ranking(S)
            f.write(f"### sim {S} (smaller = more constrained)\n\n| rank | parameter | ratio |\n|---|---|---|\n")
            f.write("\n".join(f"| {r+1} | {pretty(p)} | {frac[p]:.3f} |" for r, p in enumerate(order)))
            f.write("\n\n")
    print("  wrote captions.md")
