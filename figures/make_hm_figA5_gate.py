"""figure A5 — the target adequacy gate. per target and sim: observed value vs the
training-split maximum simulator output (the quantity hmw_gate_targets.py uses:
`train_max = out_pool[train_idx,:].max(0)`, `adequate = val <= train_max`, line 71/76).
points below the identity line are retained; above are gated (val exceeds every training
output -> the emulator must extrapolate on the output scale).

recomputed (not carried from gate_targets_*.csv): train_max from the wave-1 pool outputs
wkprev_sim{S}.npy restricted to the 2,000 training rows in split_sim{S}.rds; val from
targets_sim{S}.csv. A cross-check against gate_targets_sim{S}.csv is printed.

zero-count targets (val = 0: sim58 7, sim2 15) cannot sit on a log axis; they are trivially
adequate (0 <= train_max) and are drawn at a display floor with open markers, labelled.

PNG (300 dpi) + SVG -> results/figures/figA5_gate.{png,svg}.
"""
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HM = "results/hmer_weekly"
FIGDIR = "results/figures/07_history_matching"
CM = 1 / 2.54
COL = {74: "#0072B2", 58: "#E69F00", 2: "#009E73"}   # Okabe-Ito per-sim
SIMS = [74, 58, 2]
FLOOR = 1e-4        # display floor for val==0 (below every positive val: min 2.65e-4)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "figure.dpi": 100})


def train_idx(S):
    """read the 2,000 training indices from split_sim{S}.rds (R, 1-based) -> 0-based."""
    with tempfile.NamedTemporaryFile("r", suffix=".txt", delete=False) as f:
        tmp = f.name
    subprocess.run(["Rscript", "-e",
        f'writeLines(as.character(readRDS("{HM}/split_sim{S}.rds")$train_idx), "{tmp}")'],
        check=True, capture_output=True)
    idx = np.loadtxt(tmp, dtype=int) - 1
    os.remove(tmp)
    return idx


def main():
    fig, ax = plt.subplots(figsize=(10.5 * CM, 10.5 * CM), constrained_layout=True)
    data = {}
    for S in SIMS:
        out = np.load(f"{HM}/wkprev_sim{S}.npy")
        tmax = out[train_idx(S)].max(axis=0)
        tg = pd.read_csv(f"{HM}/targets_sim{S}.csv")
        val = tg["val"].to_numpy()
        ratio = np.where(tmax > 0, val / tmax, np.inf)
        gated = val > tmax
        # cross-check against the gate's own output
        g = pd.read_csv(f"{HM}/gate_targets_sim{S}.csv").set_index("target").loc[tg.target]
        xchk = float(np.abs(tmax - g["train_max"].to_numpy()).max())
        data[S] = dict(tg=tg, val=val, tmax=tmax, ratio=ratio, gated=gated)
        print(f"sim{S}: gated={int(gated.sum())} {list(tg.target[gated])}  "
              f"nearest non-gated ratio={ratio[~gated].max():.3f} "
              f"({tg.target[~gated].to_numpy()[ratio[~gated].argmax()]})  xcheck_train_max|Δ|={xchk:.1e}")

    lims = [8e-3, 0.8]
    ax.plot(lims, lims, color="0.5", ls="--", lw=1.2, zorder=1)
    ax.fill_between(lims, lims, [lims[1], lims[1]], color="0.85", alpha=0.35, zorder=0)  # gated region (above line)
    for S in SIMS:
        d = data[S]; val = d["val"].copy(); z = val == 0
        val_disp = np.where(z, FLOOR, val)
        keep = ~z
        ax.scatter(d["tmax"][keep], val_disp[keep], s=16, color=COL[S], alpha=0.7,
                   edgecolor="none", zorder=3)
        ax.scatter(d["tmax"][z], val_disp[z], s=18, facecolor="none", edgecolor=COL[S],
                   linewidth=0.8, zorder=3)                                    # val==0, floored
        # mark the gated target(s)
        for i in np.where(d["gated"])[0]:
            ax.scatter(d["tmax"][i], val[i], s=90, marker="*", color=COL[S], edgecolor="k",
                       linewidth=0.6, zorder=5)
            ax.annotate(f"{d['tg'].target.iloc[i]}\n(ratio {d['ratio'][i]:.2f}, GATED)",
                        xy=(d["tmax"][i], val[i]), xytext=(d["tmax"][i]*0.4, val[i]*1.5),
                        fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lims); ax.set_ylim(FLOOR/1.5, lims[1])
    ax.set_xlabel("training-split max model output\n(max over 2,000 training rows)")
    ax.set_ylabel("observed value  (weekly prevalence)")
    ax.set_title("Target adequacy gate: observed value vs training-split max\n"
                 "(below the line = retained; above = gated)", fontsize=8.5)
    handles = [Line2D([0], [0], marker="o", ls="", color=COL[S], label=f"sim {S}") for S in SIMS]
    handles += [Line2D([0], [0], marker="*", ls="", color="w", mec="k", mfc="0.7", ms=10, label="gated target"),
                Line2D([0], [0], marker="o", ls="", mfc="none", mec="0.4", label="val = 0 (at floor)")]
    ax.legend(handles=handles, fontsize=7, frameon=True, framealpha=0.9, edgecolor="0.8",
              loc="lower right", bbox_to_anchor=(0.995, 0.16))
    for ext in ("png", "svg"):
        fig.savefig(f"{FIGDIR}/figA5_gate.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("wrote figA5_gate.png + .svg")


if __name__ == "__main__":
    main()
