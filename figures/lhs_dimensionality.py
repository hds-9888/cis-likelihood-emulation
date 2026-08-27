"""Latin hypercube dimensionality figure.

y = 10000**d = 10**(4d) for d in [1, 31], with a marked point at d = 31, y = 1e124.
computed in log space (10.0 ** (4*d)) to avoid naive-power overflow. vector PDF.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

matplotlib.rcParams.update({"font.size": 9.5})

BLUE = "#1f77b4"
ORANGE = "#ff7f0e"

# curve in log space: y = 10**(4d), computed as float64 powers of ten (no overflow)
d = np.linspace(1.0, 31.0, 1000)
y = 10.0 ** (4.0 * d)

fig, ax = plt.subplots(figsize=(6.5, 3.2))

# horizontal gridlines behind the data
ax.set_axisbelow(True)
ax.grid(axis="y", color="0.85", linewidth=0.6, zorder=0)

ax.plot(d, y, color=BLUE, linewidth=1.8, solid_capstyle="round", zorder=2)

# marked point at d = 31, y = 1e124
mark_x = 31
mark_y = 1e124
ax.plot([mark_x], [mark_y], marker="o", color=ORANGE, markersize=6,
        linestyle="none", zorder=5)

ax.set_yscale("log")
ax.set_ylim(1e0, 1e130)
ax.yaxis.set_major_locator(FixedLocator([10.0 ** e for e in (0, 20, 40, 60, 80, 100, 120)]))

ax.set_xlim(1, 32)
ax.set_xticks([5, 10, 15, 20, 25, 30])

ax.set_xlabel("number of parameters")
ax.set_ylabel("number of distinct joint combinations")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig("figures/lhs_dimensionality.pdf", bbox_inches="tight")
plt.close(fig)

y31 = 10.0 ** (4.0 * 31)
print(f"y at d=31: {y31:.6e}")
print(f"marker x coordinate: {mark_x} (exactly 31: {mark_x == 31})")
