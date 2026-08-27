"""convergence diagnostics + diagnostic figures for one emulator-MCMC run (array 0..5).

reads the stored full post-burn chains (4 x 500,000 x 31); refits/reruns nothing.
log posterior is not stored, so it is RE-evaluated (emulator loglik + exact analytic
log prior) at a 25,000-per-chain subsample (every 20th post-burn draw) for the figures
that include it. which set each number comes from:
  * tables (ess/rhat/mcse): FULL post-burn, 4 x 500,000, 31 parameters.
  * figures (traces/rank/corner incl. log posterior): 25,000-per-chain subsample.
rank-normalised split R-hat (ArviZ default). colour is always by chain; nothing pooled.
"""
import os
import sys
import json
import time

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import *
import nn_learning_curve as NLC
import _s3_emulator_wrappers as W

FIGDIR = "results/figures/results_chapter_v2"
# FULL (chains) and OUTDIR (per-parameter CSV + summary JSON) are resolved per family
# inside main() -- GP: results/stage3_emulator_mcmc, NN: results/nn_es3000/stage3_emulator_mcmc.
# there is deliberately no module-level default: a single default let a 300-epoch model be
# evaluated at ES chain positions (two wrong figures), so the choice is explicit per run.
SCRATCH = os.environ.get("STAGE5_SCRATCH", "results/stage3_emulator_mcmc/ref_cache")
BURN = 500_000
SUB = 20                                     # figure subsample: every 20th -> 25,000/chain
os.makedirs(FIGDIR, exist_ok=True)
NAMES = [str(n) for n in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]
SPECS = [("gp", "ratquad", 2, 5), ("nn", "nn_tuned", 2, 4), ("gp", "ratquad", 58, 5),
         ("nn", "nn_tuned", 58, 3), ("gp", "ratquad", 74, 2), ("nn", "nn_tuned", 74, 2)]
CORNER8 = ["psir", "i0", "theta", "pi[3]", "pi[2]", "pi[4]", "beta[14]", "matrix_modifiers"]
CHAINCOL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
CM = 1 / 2.54


def load_josh(sim):
    from _s2_josh_reference import load_josh_reference
    return np.asarray(load_josh_reference(sim, SCRATCH, verbose=False)["X"], np.float64)


def main():
    tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    family, curve, sim, rep = SPECS[tid]
    tag = f"{family}_{curve}_sim{sim}_rep{rep}"
    # per-family artefact resolution (explicit; no default that could mix generations)
    assert family in ("gp", "nn"), family
    if family == "gp":
        FULL = "results/stage3_emulator_mcmc/full"                    # 300-epoch stage-3 GP chains
        OUTDIR = "results/stage3_emulator_mcmc"
        model_dir = None                                             # GP uses build_gp_wrapper
    else:
        FULL = "results/nn_es3000/stage3_emulator_mcmc/full"         # ES-3000 NN chains
        OUTDIR = "results/nn_es3000/stage3_emulator_mcmc"
        model_dir = "results/nn_es3000/stage3_emulator_mcmc/models"  # ES-3000 NN ensembles
    assert os.path.isdir(f"{FULL}/{tag}"), f"chains not found: {FULL}/{tag}"
    print(f"=== diagnostics {tag} ===", flush=True)
    print(f"    chains dir : {FULL}/{tag}", flush=True)
    print(f"    outdir     : {OUTDIR}", flush=True)
    print(f"    model dir  : {model_dir or '(GP checkpoint via build_gp_wrapper)'}", flush=True)
    t0 = time.time()

    # FULL post-burn chains (4, 500000, 31)
    arr = np.stack([np.load(f"{FULL}/{tag}/chain{ci}_full.npy")[BURN:].astype(np.float64)
                    for ci in range(4)], 0)
    meta = json.load(open(f"{FULL}/{tag}/run_meta.json"))
    acc = float(meta["acceptance_mean"])

    idata_full = az.from_dict(posterior={NAMES[p]: arr[:, :, p] for p in range(31)})
    summ = az.summary(idata_full, round_to=None)          # rhat, ess_bulk, ess_tail, mcse_*, sd
    summ = summ.reindex(NAMES)
    summ["mcse_mean_over_sd"] = summ["mcse_mean"] / summ["sd"]
    print(f"  summary done [{time.time()-t0:.0f}s]", flush=True)

    # per-parameter CSV
    perp = summ.reset_index().rename(columns={"index": "param"})
    perp.insert(0, "spec", tag); perp.insert(1, "family", family)
    perp.insert(2, "curve", curve); perp.insert(3, "sim", sim)
    perp.to_csv(f"{OUTDIR}/convergence_by_parameter_{tag}.csv", index=False)

    # table-1 row
    row = dict(spec=tag, family=family, curve=curve, sim=sim, n_train=10000,
               acceptance=acc, mean_rhat=float(summ.r_hat.mean()), max_rhat=float(summ.r_hat.max()),
               mean_ess_bulk=float(summ.ess_bulk.mean()), min_ess_bulk=float(summ.ess_bulk.min()),
               mean_ess_tail=float(summ.ess_tail.mean()), min_ess_tail=float(summ.ess_tail.min()),
               max_mcse_mean_frac_sd=float(summ.mcse_mean_over_sd.max()),
               converged=bool(summ.r_hat.max() < 1.01 and summ.ess_bulk.min() > 400
                              and summ.ess_tail.min() > 400))
    json.dump(row, open(f"{OUTDIR}/diag_summary_{tag}.json", "w"), indent=2, default=float)
    print(f"  table1 row: max_rhat={row['max_rhat']:.3f} min_ess_bulk={row['min_ess_bulk']:.0f} "
          f"min_ess_tail={row['min_ess_tail']:.0f} converged={row['converged']}", flush=True)

    # figure subsample (+ recomputed log posterior)
    sub = arr[:, ::SUB, :]                                  # (4, 25000, 31)
    ns = sub.shape[1]
    data = pd.read_csv("data/sim_output.csv", dtype={"age": "string"}, parse_dates=[2], index_col=0)
    data = data[data["sim"] == sim]
    NT = data["num_tests"].values.reshape((N_DAYS, N_STRATA))
    NP = data["obs_positives"].values.reshape((N_DAYS, N_STRATA))
    tlp = PROBABILISTIC_MODEL_CLASS(model, NP, NT, PRIORS)
    lp_of = lambda t: float(np.atleast_1d(tlp.param_array_to_dict(t)[0])[0])
    loglik, _ = (W.build_gp_wrapper(curve, sim, rep) if family == "gp"
                 else W.build_nn_wrapper(sim, rep, model_dir=model_dir))
    logpost = np.empty((4, ns))
    for ci in range(4):
        for j in range(ns):
            th = sub[ci, j]; logpost[ci, j] = loglik(th) + lp_of(th)
    print(f"  logpost recomputed on subsample [{time.time()-t0:.0f}s]", flush=True)
    VARS = NAMES + ["log_posterior"]
    stack = np.concatenate([sub, logpost[:, :, None]], axis=2)   # (4, 25000, 32)
    idata_fig = az.from_dict(posterior={VARS[p]: stack[:, :, p] for p in range(32)})

    # (4) trace grid: one panel per var, 4 chains overlaid (subsample to 3000/chain to render)
    tr = max(1, ns // 3000)
    fig, axes = plt.subplots(8, 4, figsize=(22 * CM, 30 * CM), constrained_layout=True)
    for k, name in enumerate(VARS):
        ax = axes.ravel()[k]
        for ci in range(4):
            ax.plot(stack[ci, ::tr, k], color=CHAINCOL[ci], lw=0.4, alpha=0.8)
        ax.set_title(name, fontsize=6); ax.tick_params(labelsize=5)
    fig.suptitle(f"{tag} — traces (25k/chain subsample, rendered every {tr}th; colour = chain)", fontsize=9)
    _save(fig, f"fig_diag_trace_{tag}")

    # (5) rank plots (ArviZ), same grid, on the subsample
    axes = az.plot_rank(idata_fig, var_names=VARS, figsize=(22 * CM, 30 * CM))
    fig = np.ravel(axes)[0].figure
    fig.suptitle(f"{tag} — rank plots (25k/chain subsample; uniform across chains = mixed)", fontsize=9)
    _save(fig, f"fig_diag_rank_{tag}")

    # (6) marginal overlays: 31 params, 4 chain densities + reference (black)
    ref = load_josh(sim)
    fig, axes = plt.subplots(8, 4, figsize=(22 * CM, 30 * CM), constrained_layout=True)
    for k, name in enumerate(NAMES):
        ax = axes.ravel()[k]
        lo = min(sub[:, :, k].min(), ref[:, k].min()); hi = max(sub[:, :, k].max(), ref[:, k].max())
        grid = np.linspace(lo, hi, 200)
        for ci in range(4):
            _kde(ax, sub[ci, :, k], grid, CHAINCOL[ci])
        _kde(ax, ref[:, k], grid, "k", lw=1.3)
        ax.set_title(name, fontsize=6); ax.set_yticks([]); ax.tick_params(labelsize=5)
    for k in range(31, 32): axes.ravel()[k].axis("off")
    # (top title intentionally omitted — marginal figures carry no suptitle)
    _save(fig, f"fig_diag_marginal_{tag}")

    # (7) corner over 8 params, colour by chain
    idx8 = [NAMES.index(p) for p in CORNER8]
    m = len(idx8)
    fig, axes = plt.subplots(m, m, figsize=(24 * CM, 24 * CM), constrained_layout=True)
    st = max(1, ns // 1500)
    for i in range(m):
        for j in range(m):
            ax = axes[i, j]
            if i < j:
                ax.axis("off"); continue
            if i == j:
                col = sub[:, :, idx8[i]]
                grid = np.linspace(col.min(), col.max(), 150)
                for ci in range(4): _kde(ax, sub[ci, :, idx8[i]], grid, CHAINCOL[ci])
                ax.set_yticks([])
            else:
                for ci in range(4):
                    ax.scatter(sub[ci, ::st, idx8[j]], sub[ci, ::st, idx8[i]], s=1,
                               color=CHAINCOL[ci], alpha=0.3, edgecolors="none")
            ax.tick_params(labelsize=4)
            if i == m - 1: ax.set_xlabel(CORNER8[j], fontsize=6)
            if j == 0 and i > 0: ax.set_ylabel(CORNER8[i], fontsize=6)
    fig.suptitle(f"{tag} — corner (8 params; colour = chain, never pooled)", fontsize=9)
    _save(fig, f"fig_diag_corner_{tag}")
    print(f"  figures done [{time.time()-t0:.0f}s]", flush=True)


def _kde(ax, x, grid, color, lw=0.9):
    from scipy.stats import gaussian_kde
    try:
        ax.plot(grid, gaussian_kde(x)(grid), color=color, lw=lw)
    except Exception:
        ax.hist(x, bins=40, density=True, histtype="step", color=color, lw=lw)


def _save(fig, name):
    # trace/rank -> convergence; marginal/corner -> posterior_comparison
    sub = "convergence" if name.startswith(("fig_diag_trace", "fig_diag_rank")) else "posterior_comparison"
    d = f"results/figures/05_emulator_mcmc/{sub}"
    os.makedirs(d, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{d}/{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
