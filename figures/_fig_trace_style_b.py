"""appendix trace figures in the sim1_trace.png "style B" (two-column trace + per-chain
density), reusing 07_reference_mcmc_diag.py:trace_figure() verbatim.

trace_figure() is extracted from the source with ast and exec'd unchanged — 07 has no
__main__ guard (a module-level `for sim in SIMS:` loop would run its full pipeline and
overwrite the sim*_trace.png files on import), so we cannot import it; the ast route
gives the byte-identical function without side effects.

data: post-burn chain[500000:], four chains, thinned by PLOT_thin=100 (as sim1_trace.png).
NN chains from the ES-3000 dir. no emulator, no log_posterior row. row labels are
dissertation symbols. PNG, dpi=110, bbox_inches="tight" (as 07 saved sim1_trace.png).

usage: python _fig_trace_style_b.py <run> [worst8]   run in {GP74,GP58,GP2,NN74,NN58,NN2}
default: GP74, renders both the full-31 and worst-8 variants.
"""
import os, sys, ast
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# reuse trace_figure() verbatim from 07_reference_mcmc_diag.py
_src = open("07_reference_mcmc_diag.py").read()
_fn = next(n for n in ast.parse(_src).body
           if isinstance(n, ast.FunctionDef) and n.name == "trace_figure")
exec(ast.get_source_segment(_src, _fn), globals())         # defines trace_figure(chains_thin, names, title)

PLOT_THIN = 100                                            # as sim1_trace.png
BURN = 500_000
GP_FULL = "results/stage3_emulator_mcmc/full"
NN_FULL = "results/nn_es3000/stage3_emulator_mcmc/full"     # ES-3000 NN chains
OUTDIR = "results/figures/05_emulator_mcmc/convergence"
NAMES = [str(n) for n in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]
IDX = {n: i for i, n in enumerate(NAMES)}
CLASS = {"GP": "Gaussian process emulator", "NN": "Neural network ensemble emulator"}
RUNS = {"GP74": ("GP", 74, 2, GP_FULL), "GP58": ("GP", 58, 5, GP_FULL), "GP2": ("GP", 2, 5, GP_FULL),
        "NN74": ("NN", 74, 2, NN_FULL), "NN58": ("NN", 58, 3, NN_FULL), "NN2": ("NN", 2, 4, NN_FULL)}


def sym(p):
    if p.startswith("pi["):     return rf"$\pi_{{{p[3:-1]}}}$"
    if p == "i0":               return r"$i^{+}$"
    if p == "matrix_modifiers": return r"$q_c$"
    if p == "psir":             return r"$\psi$"
    if p == "theta":            return r"$\rho$"
    if p == "beta[0]":          return r"$\sigma_\epsilon$"
    if p.startswith("beta["):   return rf"$\epsilon_{{{p[5:-1]}}}$"
    raise ValueError(p)


def load_thinned(fam, sim, rep, full):
    tag = ("gp_ratquad" if fam == "GP" else "nn_nn_tuned") + f"_sim{sim}_rep{rep}"
    return np.stack([np.load(f"{full}/{tag}/chain{ci}_full.npy")[BURN::PLOT_THIN] for ci in range(4)], 0)


def render(runkey, worst8=False):
    fam, sim, rep, full = RUNS[runkey]
    arr = load_thinned(fam, sim, rep, full)                # (4, n_thin, 31)
    if worst8:
        d = pd.read_csv("results/appendix/table_a51_convergence.csv")
        g = d[(d.family == fam) & (d.sim == sim)].sort_values("r_hat", ascending=False).head(8)
        params = list(g["param"])
        cols = [IDX[p] for p in params]
        chains_thin = arr[:, :, cols]
    else:
        params = NAMES
        chains_thin = arr
    names = [sym(p) for p in params]
    title = f"{CLASS[fam]}, synthetic dataset {sim}"
    fig = trace_figure(chains_thin, names, title)
    suffix = "_worst8" if worst8 else ""
    out = f"{OUTDIR}/fig_trace_style_b_{fam.lower()}_sim{sim}{suffix}.png"
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")         # as 07 saved sim1_trace.png
    plt.close(fig)
    n = len(names); sz = os.path.getsize(out)
    w, h = Image.open(out).size
    print(f"{runkey}{suffix}: {out}")
    print(f"   n_rows={n}  n_thin_draws/chain={chains_thin.shape[1]}  figsize=(12, {1.2*n:.1f}) in")
    print(f"   file={sz/1024:.1f} KB ({sz/1_048_576:.3f} MB)  pixels={w}x{h}  "
          f"saved≈{w/110:.2f}x{h/110:.2f} in @110dpi  canvas_height={1.2*n:.1f} in")
    return out


if __name__ == "__main__":
    run = sys.argv[1] if len(sys.argv) > 1 else "GP74"
    if len(sys.argv) > 2 and sys.argv[2] == "worst8":
        render(run, worst8=True)
    else:
        render(run, worst8=False)
        render(run, worst8=True)
