"""diagonal-only wave-density plots (leftmost-panel style of Iskauskas et al. 2024 fig 12):
per target, a filled semi-transparent KDE of the simulated output values, one curve per wave,
with the target bounds (val +/- 3 sigma_target) as vertical lines and the per-wave in-bounds
fraction annotated. no scatter, no pairs matrix. grid = 6 strata x 4 weeks (2/9/14/20).

waves: wave 0 = results/hmer_weekly/wkprev_sim{S}.npy (wave-1 pool); wave 1 =
wkprev_wave2_sim{S}.npy (wave-2 design). sim 2 shown wave-0 only (its wave-2 design was
excluded: pi[4] truth outside the design box), though wkprev_wave2_sim2.npy exists.
two waves, not four: no simulated set exists for the two-wave NROY intersection.
read-only apart from the figures; login-node plotting.
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

OUT = "results/figures"; CM = 1 / 2.54
C_W0, C_W1 = "#56B4E9", "#D55E00"                 # Okabe-Ito: wave 0 sky-blue, wave 1 vermillion
WEEKS = [2, 9, 14, 20]; STRATA = [0, 1, 2, 3, 4, 5]


def make(sim, two_wave):
    t = pd.read_csv(f"results/hmer_weekly/targets_sim{sim}.csv")
    W0 = np.load(f"results/hmer_weekly/wkprev_sim{sim}.npy")
    W1 = np.load(f"results/hmer_weekly/wkprev_wave2_sim{sim}.npy") if two_wave else None
    nr, nc = len(STRATA), len(WEEKS)
    fig, ax = plt.subplots(nr, nc, figsize=(4.8 * nc * CM, 3.2 * nr * CM))
    summ = []
    for ri, st in enumerate(STRATA):
        for ci, wk in enumerate(WEEKS):
            a = ax[ri, ci]; nm = f"prev_w{wk:02d}_s{st}"
            j = int(t.index[t.target == nm][0]); r = t[t.target == nm].iloc[0]
            lo, hi = r.val - 3 * r.sigma_target, r.val + 3 * r.sigma_target
            x0 = W0[:, j]; xs = [x0] if not two_wave else [x0, W1[:, j]]
            allx = np.concatenate(xs)
            xmax = max(np.percentile(allx, 99), hi * 1.5, hi + 3 * r.sigma_target)
            grid = np.linspace(0, xmax, 300)
            f0 = float(((x0 >= lo) & (x0 <= hi)).mean())
            a.fill_between(grid, 0, gaussian_kde(x0, bw_method="scott")(grid), color=C_W0, alpha=0.45, lw=0)
            a.plot(grid, gaussian_kde(x0, bw_method="scott")(grid), color=C_W0, lw=0.8, zorder=2)
            f1 = np.nan
            if two_wave:
                x1 = W1[:, j]; f1 = float(((x1 >= lo) & (x1 <= hi)).mean())
                d1 = gaussian_kde(x1, bw_method="scott")(grid)
                a.fill_between(grid, 0, d1, color=C_W1, alpha=0.45, lw=0, zorder=3)
                a.plot(grid, d1, color=C_W1, lw=0.9, zorder=4)
            a.axvline(lo, color="k", ls="--", lw=0.6); a.axvline(hi, color="k", ls="--", lw=0.6)
            a.set_xlim(0, xmax); a.set_yticks([]); a.tick_params(labelsize=5, length=2)
            a.set_title(nm.replace("prev_", ""), fontsize=6.5, pad=1)
            txt = f"w0 {100*f0:.0f}%" + ("" if not two_wave else f"\nw1 {100*f1:.0f}%")
            a.text(0.97, 0.93, txt, transform=a.transAxes, ha="right", va="top", fontsize=5.5,
                   color=(C_W0 if not two_wave else "k"), linespacing=1.1)
            summ.append((nm, f0, f1))
    leg = [Line2D([0], [0], color=C_W0, lw=6, alpha=0.6, label="wave 0 (wave-1 pool)")]
    if two_wave: leg.append(Line2D([0], [0], color=C_W1, lw=6, alpha=0.6, label="wave 1 (wave-2 design)"))
    leg.append(Line2D([0], [0], color="k", ls="--", lw=0.8, label="target bounds (val ± 3σ)"))
    fig.legend(handles=leg, loc="upper center", ncol=len(leg), fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 1.03))
    tag = "" if two_wave else "  (wave 0 only — wave-2 design excluded)"
    fig.suptitle(f"Simulated-output densities by wave — synthetic dataset {sim}{tag}\n"
                 f"KDE (Gaussian, Scott's rule); rows = strata 0–5, cols = weeks {WEEKS}; "
                 f"annotations = % of each wave inside the target bounds", fontsize=8, y=1.005)
    fig.supxlabel("simulated weekly prevalence", fontsize=8)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/fig_wave_density_sim{sim}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUT}/fig_wave_density_sim{sim}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"sim{sim} ({'2 waves' if two_wave else 'wave 0 only'}): wrote fig_wave_density_sim{sim}.{{png,svg}}")
    # concentration summary: median in-box across the 24 targets
    f0s = np.array([s[1] for s in summ]); f1s = np.array([s[2] for s in summ])
    print(f"  wave0 in-box median={100*np.median(f0s):.0f}% (range {100*f0s.min():.0f}-{100*f0s.max():.0f}%)")
    if two_wave:
        print(f"  wave1 in-box median={100*np.median(f1s):.0f}% (range {100*f1s.min():.0f}-{100*f1s.max():.0f}%)")
        # by week: does concentration differ early vs late?
        for wk in WEEKS:
            g=[s for s in summ if f"_w{wk:02d}_" in s[0]]
            print(f"    week {wk:02d}: wave0 {100*np.median([x[1] for x in g]):.0f}% -> wave1 {100*np.median([x[2] for x in g]):.0f}% (median over strata)")


if __name__ == "__main__":
    make(74, True); make(58, True); make(2, False)
