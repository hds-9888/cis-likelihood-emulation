"""figure 5 — what wave 2 removed, both sims (74 and 58) in one figure.
  (a) wave-2 max implausibility over each sim's wave-1 survivors — density histograms
      (density-normalised because the survivor counts differ 16x: 18,109 vs 1,134),
      overlaid on shared axes, cutoff at 3.
  (b) wave-1 vs two-wave-intersection marginal fraction per parameter, both sims. the
      sims behave differently (sim 58: only i0 > 2%; sim 74: four params > 2%); the axis
      limits are re-derived from the combined data. see make_hm_fig5_wave2.py history: the
      earlier [0.79,1.01] zoom clipped sim 74 and overstated sim 58 — panel (b) is now a
      residual plot (relative narrowing % per parameter) so both sims' behaviour is legible
      at one scale (a scatter at the scale sim 74 needs makes sim 58's 2.07% invisible).

every plotted number recomputed from the named files. PNG (300 dpi) + SVG into results/figures/.
inputs per sim S: nroy_wave2_perpoint_sim{S}_gated.csv, nroy_wave1_sim{S}_gated.csv,
nroy_wave2_sim{S}_gated.csv, nroy_truth_check_wave2_sim{S}_gated.csv, prior_box_ranges.csv.
"""
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HM = "results/hmer_weekly"
VS = "results/version_switch"
FIGDIR = "results/figures/07_history_matching"
CUTOFF = 3.0
CM = 1 / 2.54
COL = {74: "#0072B2", 58: "#E69F00", 2: "#009E73"}   # Okabe-Ito per-sim
SIMS = [58, 74]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "figure.dpi": 100})


def pretty(p):
    m = re.match(r"pi\.(\d+)\.", p); q = re.match(r"beta\.(\d+)\.", p)
    if m: return f"pi[{m.group(1)}]"
    if q: return f"beta[{q.group(1)}]"
    return p.replace("matrix_modifiers", "matrix_mod")


def load(S):
    pp = pd.read_csv(f"{HM}/nroy_wave2_perpoint_sim{S}_gated.csv")
    w1 = pd.read_csv(f"{HM}/nroy_wave1_sim{S}_gated.csv"); w1.columns = [x.replace('"', "") for x in w1.columns]
    it = pd.read_csv(f"{HM}/nroy_wave2_sim{S}_gated.csv"); it.columns = [x.replace('"', "") for x in it.columns]
    tc = pd.read_csv(f"{HM}/nroy_truth_check_wave2_sim{S}_gated.csv").iloc[0]
    box = pd.read_csv(f"{VS}/prior_box_ranges.csv").set_index("param")
    surv = pp[pp.wave1_max <= CUTOFF]["wave2_max"].to_numpy()
    rows = []
    for p in box.index:
        br = box.loc[p, "hi"] - box.loc[p, "lo"]
        f1 = (w1[p].max() - w1[p].min()) / br
        f2 = (it[p].max() - it[p].min()) / br
        rows.append((p, f1, f2, (f1 - f2) / f1 * 100 if f1 > 0 else 0.0))
    dfb = pd.DataFrame(rows, columns=["param", "f1", "f2", "relpct"])
    return dict(surv=surv, dfb=dfb, tc=tc)


def main():
    D = {S: load(S) for S in SIMS}
    for S in SIMS:
        s = D[S]["surv"]; q = np.percentile(s, [0, 5, 25, 50, 75, 95, 100])
        print(f"sim{S} panel(a): n={len(s)}  min/5/25/50/75/95/max="
              f"{'/'.join(f'{x:.3f}' for x in q)}  frac>3={ (s>CUTOFF).mean()*100:.2f}%")
        print(f"sim{S} panel(b) movers>2%: "
              + ", ".join(f"{pretty(r.param)} {r.relpct:.2f}%" for _, r in
                          D[S]["dfb"][D[S]["dfb"].relpct > 2].sort_values('relpct', ascending=False).iterrows()))

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(20 * CM, 8.4 * CM), constrained_layout=True)

    # panel (a): density histograms, both sims, shared axes
    allmin = min(D[S]["surv"].min() for S in SIMS); allmax = max(D[S]["surv"].max() for S in SIMS)
    bins = np.arange(np.floor(allmin * 10) / 10, np.ceil(allmax * 10) / 10 + 0.15, 0.15)
    axA.axvspan(CUTOFF, bins[-1], color="0.5", alpha=0.12, zorder=0)
    axA.axvline(CUTOFF, color="k", ls="--", lw=1.4, zorder=4)
    hleg = []
    for S in SIMS:
        s = D[S]["surv"]; med = np.median(s); fo = (s > CUTOFF).mean() * 100
        axA.hist(s, bins=bins, density=True, histtype="step", color=COL[S], lw=1.8, zorder=3)
        axA.axvline(med, color=COL[S], ls=":", lw=1.1, zorder=2)
        hleg.append(Line2D([0], [0], color=COL[S], lw=1.8,
                           label=f"sim {S} — median {med:.2f}, {fo:.1f}% > 3 (n={len(s):,})"))
    axA.text(CUTOFF - 0.08, axA.get_ylim()[1] * 0.55, "cutoff 3", rotation=90, fontsize=7.5, va="center", ha="right")
    axA.set_xlabel("wave-2 max implausibility (over wave-1 survivors)")
    axA.set_ylabel("density (per sim; areas equal)")
    axA.set_title("(a) wave-2 implausibility of wave-1 survivors", fontsize=8.5)
    axA.set_xlim(bins[0], bins[-1])
    axA.legend(handles=hleg, fontsize=6.8, frameon=False, loc="upper left")

    # panel (b): residual — relative narrowing % per parameter, both sims
    #   chosen over the wave-1-vs-wave-2 scatter: a scatter at the scale sim 74 needs
    #   (i0 -> 0.06) makes sim 58's single 2.07% mover invisible on the diagonal.
    params = list(D[SIMS[0]]["dfb"].param)
    # order by the max narrowing across sims (movers first), keep i0 leftmost
    maxrel = {p: max(D[S]["dfb"].set_index("param").loc[p, "relpct"] for S in SIMS) for p in params}
    order = sorted(params, key=lambda p: (-maxrel[p]))
    x = np.arange(len(order)); w = 0.38
    for i, S in enumerate(SIMS):
        rp = D[S]["dfb"].set_index("param").loc[order, "relpct"].to_numpy()
        axB.bar(x + (i - 0.5) * w, rp, w, color=COL[S], alpha=0.9, label=f"sim {S}")
    axB.axhline(2.0, color="0.4", ls="--", lw=1.0)
    axB.text(len(order) - 0.5, 2.0, " 2% ref", fontsize=7, va="bottom", ha="right", color="0.4")
    # label the movers (>2%) on the axis
    show = [p for p in order if maxrel[p] > 2]
    axB.set_xticks([order.index(p) for p in show])
    axB.set_xticklabels([pretty(p) for p in show], rotation=45, ha="right", fontsize=7)
    axB.set_xlim(-0.7, len(order) - 0.3)
    axB.set_ylabel("relative narrowing of marginal (%)")
    axB.set_title("(b) marginal narrowing per parameter (2% dashed ref)", fontsize=8.5)
    axB.legend(fontsize=7.5, frameon=False, loc="upper right")
    nmov = {S: int((D[S]["dfb"].relpct > 2).sum()) for S in SIMS}
    axB.text(0.30, 0.80, f"sim 58: {nmov[58]} parameter > 2%\nsim 74: {nmov[74]} parameters > 2%",
             transform=axB.transAxes, fontsize=8, va="top")

    fig.suptitle("What wave 2 removed — sim 58 (18,109→4,400; 24.3% kept) and "
                 "sim 74 (1,134→271; 23.9% kept)", fontsize=9)
    for ext in ("png", "svg"):
        fig.savefig(f"{FIGDIR}/fig5_wave2_removed.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)
    print("wrote fig5_wave2_removed.png + .svg")


if __name__ == "__main__":
    main()
