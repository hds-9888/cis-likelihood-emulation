"""figure 3.1 (fig_synthetic_trajectories): observed vs modelled outbreak trajectories
for the three synthetic datasets (74/58/2), against calendar dates.

test-weighted aggregation across the 6 age strata (methods 3.9.1): per day,
observed = sum(obs_positives)/sum(num_tests); modelled = sum(prevalence*num_tests)/sum(num_tests).
observed as dark-grey points, modelled prevalence as a blue line.

layout: 1x3 panels, sharey; x = real dates (31 Aug 2020 - 24 Jan 2021), month-start ticks
(year only on the first and last tick, on a second line); one shared 'Date' x-label
(supxlabel); y 'proportion positive' 0-0.14 (ticks 0.02) on the leftmost panel only;
one shared horizontal legend below; light horizontal gridlines; top/right spines hidden.
make_results_ch_figs.py conventions (sans-serif 9, Okabe-Ito). writes figures/fig_synthetic_trajectories.
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

CM = 1 / 2.54
SIMS = [74, 58, 2]                                  # decreasing total observed positives (left -> right)
C_OBS = "#404040"                                   # observed points (dark grey)
C_MOD = "#0072B2"                                   # modelled line (Okabe-Ito blue)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.dpi": 100})
OUTDIR = "figures"
NAME = "fig_synthetic_trajectories"

# study period (inclusive): 31 Aug 2020 -> 24 Jan 2021 == 147 days
DATES = pd.date_range("2020-08-31", "2021-01-24", freq="D")
assert len(DATES) == 147, f"date_range length {len(DATES)} != 147"

d = pd.read_csv("data/sim_output.csv", dtype={"age": "string"}, parse_dates=["date"], index_col=0)
agg, summary = {}, []
for s in SIMS:
    ds = d[d["sim"] == s]
    g = ds.groupby("date")
    obs = (g["obs_positives"].sum() / g["num_tests"].sum()).sort_index()               # test-weighted observed
    mod = g.apply(lambda x: np.average(x["prevalence"], weights=x["num_tests"])).sort_index()  # test-weighted modelled
    assert len(obs) == 147, f"sim{s}: {len(obs)} days != 147"
    # the data's own dates must coincide with the constructed calendar axis
    assert (obs.index.values == DATES.values).all(), f"sim{s}: data dates != study calendar"
    agg[s] = dict(obs=obs.values, mod=mod.values)
    summary.append(dict(sim=s, total_positives=int(ds["obs_positives"].sum()),
                        obs_max=float(obs.values.max()), mod_max=float(mod.values.max())))

# month-start ticks within the period; year is shown only on the first and last of these
_MONTH_TICKS = pd.date_range(DATES[0], DATES[-1], freq="MS")     # Sep 1, Oct 1, Nov 1, Dec 1, Jan 1
_FIRST = (_MONTH_TICKS[0].year, _MONTH_TICKS[0].month)           # Sep 2020
_LAST = (_MONTH_TICKS[-1].year, _MONTH_TICKS[-1].month)          # Jan 2021


def _month_fmt(x, pos):
    dt = mdates.num2date(x)
    if (dt.year, dt.month) in (_FIRST, _LAST):
        return dt.strftime("%b\n%Y")                            # year on 1st & last tick, 2nd line
    return dt.strftime("%b")


def main():
    fig, axes = plt.subplots(1, 3, figsize=(17 * CM, 6.6 * CM), sharey=True, constrained_layout=True)
    for ax, s in zip(axes, SIMS):
        a = agg[s]
        ax.plot(DATES, a["mod"], color=C_MOD, lw=1.4, zorder=3, label="modelled prevalence")
        ax.scatter(DATES, a["obs"], s=7, color=C_OBS, alpha=0.75, zorder=4,
                   edgecolor="none", label="observed proportion positive")
        ax.set_title(f"Synthetic dataset {s}", fontsize=8)
        ax.xaxis.set_major_locator(mdates.MonthLocator())        # ticks at the start of each month
        ax.xaxis.set_major_formatter(FuncFormatter(_month_fmt))
        ax.set_ylim(0, 0.14)
        ax.set_yticks(np.arange(0, 0.14 + 1e-9, 0.02))
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("proportion positive", fontsize=9)        # y-label on leftmost only
    fig.supxlabel("Date", fontsize=9)                            # one shared, centred x-label
    handles = [Line2D([0], [0], color=C_MOD, lw=1.4, label="modelled prevalence"),
               Line2D([0], [0], marker="o", ls="", color=C_OBS, ms=4, alpha=0.75,
                      label="observed proportion positive")]
    fig.legend(handles=handles, fontsize=7.5, frameon=False, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, -0.02))  # one shared legend below the 'Date' label

    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(f"{OUTDIR}/{NAME}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/{NAME}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUTDIR}/{NAME}.pdf/.png")
    print(pd.DataFrame(summary).to_string(index=False))
    over = [r["sim"] for r in summary if r["obs_max"] > 0.14]
    if over:
        print(f"NOTE: observed max exceeds the 0.14 ceiling for sim{over} "
              f"(max obs = {max(r['obs_max'] for r in summary):.4f}) -> those points clip at the top.")


if __name__ == "__main__":
    main()
