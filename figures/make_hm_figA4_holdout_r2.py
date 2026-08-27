"""figure A4 — held-out R² by week and stratum. one facet per sim; x = week index (0-20)
parsed from the target name (prev_wWW_sS); y = held-out R² from valdiag_sim{S}.csv
(column `holdout_r2` — the held-out fold, not emdiag's training-surface adj_r2); stratum
distinguished by colour. question: ρ rises monotonically with week — does held-out
emulator quality fall the same way? the caption reports what the trend actually is.

every number recomputed from valdiag_sim{S}.csv. PNG (300 dpi) + SVG -> results/figures/.
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HM = "results/hmer_weekly"
FIGDIR = "results/figures/07_history_matching"
CM = 1 / 2.54
SIMS = [74, 58, 2]
SIMLAB = {74: "sim 74", 58: "sim 58", 2: "sim 2"}
SCOL = {0: "#0072B2", 1: "#E69F00", 2: "#009E73", 3: "#CC79A7", 4: "#56B4E9", 5: "#D55E00"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "figure.dpi": 100})


def main():
    fig, axes = plt.subplots(1, 3, figsize=(19 * CM, 6.5 * CM), sharey=True, constrained_layout=True)
    for ax, S in zip(axes, SIMS):
        v = pd.read_csv(f"{HM}/valdiag_sim{S}.csv")
        v["target"] = v["target"].str.replace('"', "")
        wk = v["target"].str.extract(r"prev_w(\d+)_s(\d+)").astype(int)
        v["week"] = wk[0]; v["stratum"] = wk[1]
        for st in range(6):
            d = v[v.stratum == st].sort_values("week")
            ax.plot(d.week, d.holdout_r2, "-o", color=SCOL[st], ms=3, lw=1.0, alpha=0.85)
        rho, p = spearmanr(v.week, v.holdout_r2)
        early = v[v.week <= 5].holdout_r2.median(); late = v[v.week >= 15].holdout_r2.median()
        ax.set_title(f"{SIMLAB[S]}   (Spearman ρ_wk={rho:+.2f})", fontsize=9)
        ax.set_xlabel("week index (0–20)")
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.axhline(0, color="0.85", lw=0.6)
        ax.text(0.03, 0.03, f"median R²: wk0–5 {early:.2f} → wk15–20 {late:.2f}",
                transform=ax.transAxes, fontsize=6.8, va="bottom")
        print(f"sim{S}: holdout_r2 vs week Spearman={rho:+.3f} (p={p:.1e})  "
              f"median wk0-5={early:.3f} wk15-20={late:.3f}  overall[min={v.holdout_r2.min():.3f},"
              f"med={v.holdout_r2.median():.3f},max={v.holdout_r2.max():.3f}]")
    axes[0].set_ylabel("held-out R² (per target)")
    handles = [Line2D([0], [0], color=SCOL[st], marker="o", ms=4, label=f"stratum {st}") for st in range(6)]
    fig.legend(handles=handles, fontsize=7.5, frameon=False, ncol=6,
               loc="outside upper center")
    for ext in ("png", "svg"):
        fig.savefig(f"{FIGDIR}/figA4_holdout_r2.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)
    print("wrote figA4_holdout_r2.png + .svg")


if __name__ == "__main__":
    main()
