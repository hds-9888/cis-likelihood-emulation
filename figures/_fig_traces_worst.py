"""appendix A.5.2 parameter-trace figure: the four worst-mixing parameters (by rank-normalised
split R-hat) for each of the six emulator-MCMC runs — 6 rows x 4 columns = 24 panels.

rows are table 4.1 order (GP74, NN74, GP58, NN58, GP2, NN2); each row's columns hold that run's
own 1st..4th worst parameter, so different rows show different parameters. data is post-burn-in
only, with NN chains taken from the ES-3000 dir (results/nn_es3000/...), not the 300-epoch shared
dir. values are on the sampling (inference) scale: logit for pi and i^+, log for q_c,
sigma_epsilon and rho, natural otherwise. thinning via env TRACE_THIN (default 200).
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

CM = 1 / 2.54
CHAINCOL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]      # chain 0..3, consistent across panels
BURN = 500_000
THIN = int(os.environ.get("TRACE_THIN", "200"))
GP_FULL = "results/stage3_emulator_mcmc/full"
NN_FULL = "results/nn_es3000/stage3_emulator_mcmc/full"       # ES-3000 NN chains
OUT = "results/figures/05_emulator_mcmc/convergence/fig_traces_worst.pdf"

NAMES = [str(n) for n in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]
IDX = {n: i for i, n in enumerate(NAMES)}
# family, sim, rep, chain-dir   (table 4.1 row order)
ROWS = [("GP", 74, 2, GP_FULL), ("NN", 74, 2, NN_FULL), ("GP", 58, 5, GP_FULL),
        ("NN", 58, 3, NN_FULL), ("GP", 2, 5, GP_FULL), ("NN", 2, 4, NN_FULL)]


def sym(p):
    if p.startswith("pi["):     return rf"$\pi_{{{p[3:-1]}}}$"
    if p == "i0":               return r"$i^{+}$"
    if p == "matrix_modifiers": return r"$q_c$"
    if p == "psir":             return r"$\psi$"
    if p == "theta":            return r"$\rho$"
    if p == "beta[0]":          return r"$\sigma_\epsilon$"
    if p.startswith("beta["):   return rf"$\epsilon_{{{p[5:-1]}}}$"
    raise ValueError(p)


d = pd.read_csv("results/appendix/table_a51_convergence.csv")
sel = {}
for fam, sim, rep, full in ROWS:
    g = d[(d.family == fam) & (d.sim == sim)].sort_values("r_hat", ascending=False).head(4)
    sel[(fam, sim)] = list(g[["param", "r_hat"]].itertuples(index=False, name=None))

fig, axes = plt.subplots(6, 4, figsize=(20 * CM, 26 * CM), sharex=True, constrained_layout=True)
picked = []
for r, (fam, sim, rep, full) in enumerate(ROWS):
    tag = ("gp_ratquad" if fam == "GP" else "nn_nn_tuned") + f"_sim{sim}_rep{rep}"
    params = sel[(fam, sim)]
    cols = [IDX[p] for p, _ in params]
    chains = [np.load(f"{full}/{tag}/chain{ci}_full.npy")[BURN::THIN][:, cols] for ci in range(4)]
    n = chains[0].shape[0]
    iters = BURN + np.arange(n) * THIN
    for c, (p, rh) in enumerate(params):
        ax = axes[r, c]
        for ci in range(4):
            ax.plot(iters, chains[ci][:, c], color=CHAINCOL[ci], lw=0.3, alpha=0.85, rasterized=True)
        ax.set_title(rf"{sym(p)}  $\hat{{R}}$={rh:.4f}", fontsize=7)
        ax.tick_params(labelsize=5)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        if c == 0:
            ax.set_ylabel(f"{fam}, dataset {sim}", fontsize=8)
        if r == 5:
            ax.set_xlabel("iteration (post burn-in)", fontsize=6)
            ax.set_xticks([500_000, 750_000, 1_000_000]); ax.set_xticklabels(["0.5M", "0.75M", "1M"])
        picked.append((f"{fam} sim{sim}", c + 1, p, float(rh)))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150)                                     # rasterised lines at 150 dpi; axes/text vector
plt.close(fig)

sz = os.path.getsize(OUT)
print(f"THINNING FACTOR = {THIN}  (~{(1_000_000-BURN)//THIN} points/chain from the {1_000_000-BURN} post-burn draws)")
print(f"wrote {OUT}  ({sz/1024:.1f} KB = {sz/1_048_576:.3f} MB)")
print("\n6x4 selected parameters (run, column, code, symbol, R-hat):")
for run, col, p, rh in picked:
    print(f"  {run:9} col{col}  {p:16} {sym(p):18} R_hat={rh:.4f}")
