"""prior-space emulator accuracy at n=10,000 (the fixed-budget counterpart to the
fig-4.1 learning curves), as a dot-and-interval plot. three panels, one per dataset, stacked and sharing the
x-axis; one column per emulator (5 GP kernels then 2 NN ensembles, same order in
every panel, GP group left of the NN group). for each emulator a black filled marker
sits at the median NRMSE over the 5 replicate designs and a vertical line spans the
interquartile range. linear y-axis, 0 to 0.10.

quartiles from 5 points: numpy default (linear interpolation). for 5 sorted values
Q1 = the 2nd value, median = the 3rd, Q3 = the 4th; the interval spans [Q1, Q3].

styling follows _fig_computational_cost_es.py so the two read as a pair: CM units,
18x20 cm, 3 stacked panels, black markers, panel titles '(a)/(b)/(c)' at fontsize 9,
grid on the value axis only, 7.5 pt category labels. read-only w.r.t. plotdata_fig1.csv.
writes fig_prior_accuracy_10k.{pdf,png} + _plotdata.csv under results/nn_es3000/figures/.
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

OUT = "results/nn_es3000/figures"; os.makedirs(OUT, exist_ok=True)
CM = 1 / 2.54
SIMS = [74, 58, 2]
# left-to-right order: five GP kernels, then the two NN ensembles (grouped by class)
ORDER = ["rbf", "matern52", "matern32", "matern12", "ratquad", "nn_tuned", "nn_diversified"]
LAB = {"rbf": "GP squared\nexponential", "matern52": "GP Matérn-5/2", "matern32": "GP Matérn-3/2",
       "matern12": "GP Matérn-1/2", "ratquad": "GP rational\nquadratic",
       "nn_tuned": "NN tuned", "nn_diversified": "NN diversified"}
IS_NN = {c: c.startswith("nn") for c in ORDER}
PANEL = {74: "(a) Synthetic dataset 74", 58: "(b) Synthetic dataset 58", 2: "(c) Synthetic dataset 2"}

# horizontal positions: a small gap between the GP block and the NN block
XPOS = {}
x = 0.0
for i, c in enumerate(ORDER):
    if i > 0 and IS_NN[c] and not IS_NN[ORDER[i - 1]]:
        x += 0.6                                         # extra gap between GP and NN groups
    XPOS[c] = x
    x += 1.0

d = pd.read_csv(f"{OUT}/plotdata_fig1.csv")
d = d[d["rep"].astype(str).str.isdigit() & (d["n_train"] == 10000)].copy()

# per (sim, emulator): median + Q1/Q3 (numpy linear interp) over the 5 reps
rows = {}
plotrows = []
for s in SIMS:
    for c in ORDER:
        v = np.sort(d[(d.sim == s) & (d.cls == c)]["nrmse"].to_numpy())
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        rows[(s, c)] = (float(med), float(q1), float(q3))
        plotrows.append(dict(dataset=s, emulator=c, median=med, q1=q1, q3=q3,
                             iqr=q3 - q1, n_rep=len(v)))
pd.DataFrame(plotrows).to_csv(f"{OUT}/fig_prior_accuracy_10k_plotdata.csv", index=False)

fig, axes = plt.subplots(3, 1, figsize=(18 * CM, 20 * CM), sharex=True, sharey=True,
                         constrained_layout=True)
for ax, s in zip(axes, SIMS):
    for c in ORDER:
        med, q1, q3 = rows[(s, c)]
        xp = XPOS[c]
        ax.vlines(xp, q1, q3, color="black", lw=1.7, zorder=2)          # IQR interval
        ax.plot(xp, med, marker="o", ms=6.2, color="black", zorder=3)   # median marker
    ax.set_ylim(0, 0.10)
    ax.set_ylabel("NRMSE")
    ax.set_title(PANEL[s], fontsize=9)
    ax.grid(axis="y", which="major", color="0.85", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.02, 0.04, 0.06, 0.08, 0.10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))

axes[-1].set_xticks([XPOS[c] for c in ORDER])
axes[-1].set_xticklabels([LAB[c] for c in ORDER], fontsize=7.5)
axes[-1].set_xlim(XPOS[ORDER[0]] - 0.7, XPOS[ORDER[-1]] + 0.7)

for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_prior_accuracy_10k.{ext}", dpi=300 if ext == "png" else None,
                bbox_inches="tight")
plt.close(fig)
print(f"wrote {OUT}/fig_prior_accuracy_10k.{{pdf,png}} + _plotdata.csv")
for s in SIMS:
    for c in ORDER:
        m, a, b = rows[(s, c)]
        print(f"  sim{s:<3d} {c:16s} median={m:.4f}  IQR=[{a:.4f}, {b:.4f}]")
