"""NROY size vs wave number, one line per dataset — the direct picture of parameter-space
narrowing. every number read from the primary NROY / truth-check CSVs (not a report file).
panel A: NROY as a fraction of the prior box, log y. panel B (optional): the truth's
implausibility at each wave, linear y, cutoff 3 marked. read-only apart from the figure.
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/figures"; CM = 1 / 2.54; H = "results/hmer_weekly"
SIMCOL = {74: "#0072B2", 58: "#E69F00", 2: "#009E73"}    # existing per-sim colours (Okabe-Ito)

# read primary files
NROY = {}; TIMP = {}
for s in (74, 58, 2):
    tc = pd.read_csv(f"{H}/nroy_truth_check_sim{s}_gated.csv").iloc[0]
    ng = int(tc.n_grid)
    w1 = len(pd.read_csv(f"{H}/nroy_wave1_sim{s}_gated.csv"))
    fr = [(0, 100.0), (1, 100.0 * w1 / ng)]
    ti = [(1, float(tc.truth_implausibility))]
    if os.path.exists(f"{H}/nroy_wave2_sim{s}_gated.csv"):
        w2 = len(pd.read_csv(f"{H}/nroy_wave2_sim{s}_gated.csv"))
        tc2 = pd.read_csv(f"{H}/nroy_truth_check_wave2_sim{s}_gated.csv").iloc[0]
        fr.append((2, 100.0 * w2 / ng)); ti.append((2, float(tc2.truth_wave2_max)))
    NROY[s] = fr; TIMP[s] = ti


def draw_nroy(ax):
    for s in (74, 58, 2):
        xs = [w for w, _ in NROY[s]]; ys = [f for _, f in NROY[s]]
        ax.plot(xs, ys, "-o", color=SIMCOL[s], lw=1.8, ms=6, label=f"sim {s}", zorder=3)
        for (w, f), off in zip(NROY[s], [(0, 8), (6, 6), (6, -12)][:len(NROY[s])]):
            ax.annotate(f"{f:.3g}%".replace("100%", "100%"), (w, f), textcoords="offset points",
                        xytext=off, fontsize=7, color=SIMCOL[s], ha="left")
    ax.set_yscale("log"); ax.set_xticks([0, 1, 2]); ax.set_xlim(-0.15, 2.35)
    ax.set_ylim(0.3, 160)
    ax.set_xlabel("wave"); ax.set_ylabel("NROY size (% of prior box, log scale)")
    ax.set_title("(a) parameter-space narrowing", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def draw_timp(ax):
    for s in (74, 58, 2):
        xs = [w for w, _ in TIMP[s]]; ys = [v for _, v in TIMP[s]]
        ax.plot(xs, ys, "-o", color=SIMCOL[s], lw=1.8, ms=6, label=f"sim {s}", zorder=3)
        for w, v in TIMP[s]:
            ax.annotate(f"{v:.2f}", (w, v), textcoords="offset points", xytext=(6, 5),
                        fontsize=7, color=SIMCOL[s])
    ax.axhline(3.0, color="0.3", ls="--", lw=1.0)
    ax.text(-0.1, 3.04, "cutoff = 3", fontsize=7, va="bottom", ha="left", color="0.3")
    ax.set_xticks([0, 1, 2]); ax.set_xlim(-0.15, 2.5); ax.set_ylim(1.2, 3.3)
    ax.set_xlabel("wave"); ax.set_ylabel("implausibility at the truth")
    ax.set_title("(b) region tightens around the truth", fontsize=9)


def render(two_panel, name):
    if two_panel:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(20 * CM, 8.5 * CM), constrained_layout=True)
        draw_nroy(a1); draw_timp(a2)
    else:
        fig, a1 = plt.subplots(figsize=(11 * CM, 9 * CM), constrained_layout=True)
        draw_nroy(a1)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


render(True, "fig_nroy_by_wave")
render(False, "fig_nroy_by_wave_1panel")
print("NROY fractions (from primary files):")
for s in (74, 58, 2):
    print(f"  sim{s}: " + " -> ".join(f"w{w} {f:.3f}%" for w, f in NROY[s])
          + "  | truth impl " + ", ".join(f"w{w} {v:.4f}" for w, v in TIMP[s]))
print("per-wave removed: sim74 w0->w1 %.1f%%, w1->w2 %.1f%%; sim58 %.1f%%, %.1f%%; sim2 w0->w1 %.1f%%" % (
    100*(1-NROY[74][1][1]/100), 100*(1-NROY[74][2][1]/NROY[74][1][1]),
    100*(1-NROY[58][1][1]/100), 100*(1-NROY[58][2][1]/NROY[58][1][1]),
    100*(1-NROY[2][1][1]/100)))
print("wrote fig_nroy_by_wave and fig_nroy_by_wave_1panel (.png/.svg)")
