"""single-panel companion to posterior_volume.md: fraction of the prior box occupied by
each region, log axis, one lane per dataset. reads the scratchpad JSON written by
_posterior_volume.py (no simulator, no recompute). Okabe-Ito palette."""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SCRATCH = os.environ.get("PV_SCRATCH", ".")
OUT = "results/figures/09_posterior_volume"; os.makedirs(OUT, exist_ok=True)
CM = 1 / 2.54
R = json.load(open(f"{SCRATCH}/pv_main.json"))
NROY = {"74": dict(w1=1134, w2=271), "58": dict(w1=18109, w2=4400), "2": dict(w1=36759, w2=None)}
SIMS = ["74", "58", "2"]; NGRID = 50000
C_NROY, C_BBOX, C_GAUSS = "#0072B2", "#E69F00", "#D55E00"

fig, ax = plt.subplots(figsize=(15 * CM, 11 * CM), constrained_layout=True)
x = np.arange(len(SIMS))
ax.axhline(1.0, color="0.5", lw=1.0, ls="--", zorder=1)
ax.text(len(SIMS) - 0.5, 1.0, "prior box", color="0.4", fontsize=7.5, va="bottom", ha="right")

for xi, s in zip(x, SIMS):
    r = R[s]; nr = NROY[s]
    w1 = nr["w1"] / NGRID
    fb = 10 ** r["log10_bbox"]; fg = 10 ** r["log10_gauss"]
    # sparsity gap: faint connector from lowest NROY down to the Gaussian posterior
    lowest_nroy = (nr["w2"] / NGRID) if nr["w2"] is not None else w1
    ax.plot([xi, xi], [lowest_nroy, fg], color="0.8", lw=6, solid_capstyle="round", zorder=1)
    ax.scatter(xi, w1, marker="o", s=55, color=C_NROY, zorder=3)
    if nr["w2"] is not None:
        ax.scatter(xi, nr["w2"] / NGRID, marker="o", s=55, facecolors="white",
                   edgecolors=C_NROY, linewidths=1.6, zorder=3)
    ax.scatter(xi, fb, marker="s", s=48, color=C_BBOX, zorder=3)
    ax.scatter(xi, fg, marker="D", s=42, color=C_GAUSS, zorder=3)
    # gap annotation (orders of magnitude, lowest NROY -> Gaussian posterior)
    gap = np.log10(lowest_nroy) - r["log10_gauss"]
    ax.text(xi + 0.14, np.sqrt(lowest_nroy * fg), f"{gap:.0f} dex", fontsize=7,
            color="0.35", va="center", ha="left", rotation=90)

ax.set_yscale("log")
ax.set_ylim(10 ** -12, 3)
ax.set_xticks(x); ax.set_xticklabels([f"synthetic dataset {s}" for s in SIMS], fontsize=8.5)
ax.set_ylabel("fraction of the prior box (log scale)", fontsize=9)
ax.grid(axis="y", which="major", color="0.9", lw=0.6); ax.set_axisbelow(True)
ax.tick_params(axis="x", length=0)
handles = [
    Line2D([], [], marker="o", ls="", color=C_NROY, ms=7, label="wave-1 NROY"),
    Line2D([], [], marker="o", ls="", mfc="white", mec=C_NROY, mew=1.6, ms=7, label="two-wave NROY"),
    Line2D([], [], marker="s", ls="", color=C_BBOX, ms=7, label="posterior (bounding box)"),
    Line2D([], [], marker="D", ls="", color=C_GAUSS, ms=6.5, label="posterior (Gaussian volume)"),
]
ax.legend(handles=handles, fontsize=7.5, loc="center left", bbox_to_anchor=(0.30, 0.42),
          frameon=False, ncol=1)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_volume_comparison.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
plt.close(fig)
print(f"wrote {OUT}/fig_volume_comparison.{{pdf,png}}")
