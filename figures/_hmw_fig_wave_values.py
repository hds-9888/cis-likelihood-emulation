"""recreate Iskauskas et al. (2024) fig 12 (wave_values) for this project: a pairs matrix of
simulator outputs coloured by wave. lower triangle = full-range output scatter + target box;
upper triangle = same zoomed to val +/- 6 sigma_target (box = val +/- 3 sigma, the central half);
diagonal = per-wave density with the bounds as vertical lines.

two waves only (paper has four): wave 0 = wave-1 training pool, wave 1 = wave-2 design. no
simulated set exists for the two-wave NROY intersection (those are emulator-scored grid points).
read-only apart from the figure. login-node plotting; no simulator, no combined emulator artefacts.
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

OUT = "results/figures"; CM = 1 / 2.54
C_W0, C_W1 = "#56B4E9", "#D55E00"            # Okabe-Ito: wave 0 sky blue, wave 1 vermillion (on top)
STRAT = 3; WEEKS = [0, 5, 10, 15, 20]
NAMES = [f"prev_w{w:02d}_s{STRAT}" for w in WEEKS]
LAB = [f"w{w:02d}·s{STRAT}" for w in WEEKS]
ZMARGIN = 6.0                                # zoom half-window = val +/- ZMARGIN*sigma_target


def make(sim):
    t = pd.read_csv(f"results/hmer_weekly/targets_sim{sim}.csv")
    idx = [int(t.index[t.target == nm][0]) for nm in NAMES]
    W0 = np.load(f"results/hmer_weekly/wkprev_sim{sim}.npy")[:, idx]
    W1 = np.load(f"results/hmer_weekly/wkprev_wave2_sim{sim}.npy")[:, idx]
    vals = np.array([t[t.target == nm].val.iloc[0] for nm in NAMES])
    sig = np.array([t[t.target == nm].sigma_target.iloc[0] for nm in NAMES])
    lo, hi = vals - 3 * sig, vals + 3 * sig
    full = [(0.0, max(W0[:, j].max(), W1[:, j].max()) * 1.03) for j in range(len(NAMES))]
    zoom = [(vals[j] - ZMARGIN * sig[j], vals[j] + ZMARGIN * sig[j]) for j in range(len(NAMES))]
    n = len(NAMES)

    fig, ax = plt.subplots(n, n, figsize=(20 * CM, 20 * CM))
    for i in range(n):
        for j in range(n):
            a = ax[i, j]
            if i == j:                                   # diagonal: density per wave, full range
                x0, x1 = full[j]; bins = np.linspace(x0, x1, 70)
                a.hist(W0[:, j], bins=bins, density=True, histtype="stepfilled", color=C_W0, alpha=0.5)
                a.hist(W1[:, j], bins=bins, density=True, histtype="step", color=C_W1, lw=1.2)
                a.axvline(lo[j], color="k", ls="--", lw=0.7); a.axvline(hi[j], color="k", ls="--", lw=0.7)
                a.set_xlim(x0, x1); a.set_yticks([])
                a.set_title(LAB[j], fontsize=8, pad=2)
            else:
                xr, yr = (full[j], full[i]) if i > j else (zoom[j], zoom[i])   # lower full, upper zoom
                a.scatter(W0[:, j], W0[:, i], s=3, color=C_W0, alpha=0.10, edgecolors="none", zorder=1, rasterized=True)
                a.scatter(W1[:, j], W1[:, i], s=3, color=C_W1, alpha=0.30, edgecolors="none", zorder=2, rasterized=True)
                a.add_patch(Rectangle((lo[j], lo[i]), hi[j] - lo[j], hi[i] - lo[i],
                                      fill=False, edgecolor="k", lw=0.9, zorder=3))
                a.set_xlim(*xr); a.set_ylim(*yr)
            a.tick_params(labelsize=5, length=2)
            if i < n - 1: a.set_xticklabels([])
            if j > 0 and not (i == j): a.set_yticklabels([])
            if j == 0 and i != 0: a.set_ylabel(LAB[i], fontsize=8)
            if i == n - 1: a.set_xlabel(LAB[j], fontsize=8)

    leg = [Line2D([0], [0], marker="o", ls="", color=C_W0, label="wave 0 (wave-1 pool)"),
           Line2D([0], [0], marker="o", ls="", color=C_W1, label="wave 1 (wave-2 design)"),
           Line2D([0], [0], color="k", lw=0.9, label="target box (val ± 3σ)")]
    fig.legend(handles=leg, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.suptitle(f"Simulator-output pairs by wave — synthetic dataset {sim} (stratum {STRAT})\n"
                 f"lower: full range · upper: zoom to val ± {ZMARGIN:.0f}σ · diagonal: density",
                 fontsize=9, y=0.99)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/fig_wave_values_sim{sim}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUT}/fig_wave_values_sim{sim}.svg", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # report concentration
    print(f"sim{sim}: targets {NAMES}")
    for j, nm in enumerate(NAMES):
        f0 = ((W0[:, j] >= lo[j]) & (W0[:, j] <= hi[j])).mean() * 100
        f1 = ((W1[:, j] >= lo[j]) & (W1[:, j] <= hi[j])).mean() * 100
        print(f"  {nm}: box=[{lo[j]:.4f},{hi[j]:.4f}]  wave0 in-box={f0:.1f}% std={W0[:,j].std():.4f}  "
              f"wave1 in-box={f1:.1f}% std={W1[:,j].std():.4f}")
    print(f"  wrote {OUT}/fig_wave_values_sim{sim}.{{png,svg}}")


if __name__ == "__main__":
    for s in (74, 58):
        make(s)
