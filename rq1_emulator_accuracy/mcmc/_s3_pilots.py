"""stage 3 — pilot emulator-MCMC runs (4 chains x 20,000) for one selected emulator.

Blake et al.'s adaptive sampler is used unmodified (SingleBlockAMGS); only the log
likelihood is swapped for the emulator. target = emulator_loglik(theta) + exact analytic
log_prior(theta). the prior is not emulated; log_prior_of is verified against the npz
log_prior column before any chain runs.

usage:  python _s3_pilots.py <task_id 0..5>     (or SLURM_ARRAY_task_ID)
reports per run: wall/1000 iters, implied full-run cost, acceptance rate, whether the
chain moves or sticks, fraction of samples outside the training box (lhs_bounds, the
0.5/99.5 prior percentiles). saves chains + seeds + metrics under
results/stage3_emulator_mcmc/pilots/<spec>/.  stage 3 pilots only — not the full runs.
"""
import json
import os
import sys
import time

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats as sstats

from config import *   # PRIORS, PROBABILISTIC_model_CLASS, model, N_DAYS, N_strata
from covid19_seir.mcmc.single_block_adapt_mcmc import SingleBlockAMGS

import nn_learning_curve as NLC
import _s3_emulator_wrappers as W

N_CHAINS = 4
PILOT_ITERS = 20_000
FULL_ITERS = 1_000_000
OUTROOT = "results/stage3_emulator_mcmc/pilots"

# (family, curve/model, sim, rep) — the six selected
SPECS = [("gp", "ratquad", 2, 5), ("nn", "nn_tuned", 2, 4),
         ("gp", "ratquad", 58, 5), ("nn", "nn_tuned", 58, 3),
         ("gp", "ratquad", 74, 2), ("nn", "nn_tuned", 74, 2)]


def setup(sim):
    data = pd.read_csv("data/sim_output.csv", dtype={"age": "string"},
                       parse_dates=[2], index_col=0)
    data = data[data["sim"] == sim]
    NT = data["num_tests"].values.reshape((N_DAYS, N_STRATA))
    NP = data["obs_positives"].values.reshape((N_DAYS, N_STRATA))
    tlp = PROBABILISTIC_MODEL_CLASS(model, NP, NT, PRIORS)   # for prior + start draws
    return tlp


def build_wrapper(family, curve, sim, rep):
    if family == "gp":
        return W.build_gp_wrapper(curve, sim, rep)
    # 300-epoch models intended here: pilots are the fixed-epoch stage-3 run, not ES-3000.
    return W.build_nn_wrapper(sim, rep, model_dir="results/stage3_emulator_mcmc/models")


def main():
    tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    family, curve, sim, rep = SPECS[tid]
    tag = f"{family}_{curve}_sim{sim}_rep{rep}"
    outdir = f"{OUTROOT}/{tag}"; os.makedirs(outdir, exist_ok=True)
    print(f"=== PILOT {tag}  ({N_CHAINS} chains x {PILOT_ITERS}) ===", flush=True)

    tlp = setup(sim)
    N_PARAMS = tlp.n_params
    lo, hi = NLC.lhs_bounds(sim)                       # training box = 0.5/99.5 percentiles

    def log_prior_of(theta):
        return float(np.atleast_1d(tlp.param_array_to_dict(theta)[0])[0])

    # verify the analytic prior is exact against the npz log_prior column
    d = np.load(f"results/stage2_posterior/test_design_sim{sim}.npz")
    Xchk = np.ascontiguousarray(d["X"], np.float64)
    lp_ref = d["log_prior"].astype(np.float64)
    lp_got = np.array([log_prior_of(Xchk[i]) for i in range(len(Xchk))])
    prior_maxabs = float(np.max(np.abs(lp_got - lp_ref)))
    print(f"  log_prior_of vs npz log_prior: max|diff|={prior_maxabs:.3e} "
          f"{'OK' if prior_maxabs < 1e-6 else 'MISMATCH'}", flush=True)

    loglik, wmeta = build_wrapper(family, curve, sim, rep)

    class EmulatorTarget:
        """matches the LogPosteriorBetaBinomial interface the sampler expects:
        target(theta) = emulator log-likelihood + exact analytic log prior."""
        def __init__(self):
            self.n_params = N_PARAMS
        def __call__(self, theta):
            return loglik(theta) + log_prior_of(theta)
    target = EmulatorTarget()

    seeds, chains, elapsed = [], [], []
    for ci in range(N_CHAINS):
        seed = sim * 100_000 + rep * 100 + ci          # deterministic, recorded
        seeds.append(seed)
        np.random.seed(seed)
        start_dict = {k: v.draw_from_prior() for k, v in PRIORS.items()}
        start_dict["psir"] = sstats.norm.rvs(size=1, loc=0.056, scale=0.01)
        start = tlp.param_value_dict_to_array(start_dict)
        for _ in range(20):
            if np.isfinite(target(start)):
                break
            start_dict = {k: v.draw_from_prior() for k, v in PRIORS.items()}
            start_dict["psir"] = sstats.norm.rvs(size=1, loc=0.056, scale=0.01)
            start = tlp.param_value_dict_to_array(start_dict)
        t0 = time.perf_counter()
        mcmc = SingleBlockAMGS(target, start, iterations=PILOT_ITERS)
        mcmc._verbose = False
        chain = np.asarray(mcmc.run())
        dt = time.perf_counter() - t0
        elapsed.append(dt); chains.append(chain)
        np.save(f"{outdir}/chain{ci}.npy", chain)
        moved = np.any(np.diff(chain, axis=0) != 0, axis=1)
        acc = float(moved.mean())
        print(f"  chain{ci} seed={seed}: {dt:.0f}s  {dt/PILOT_ITERS*1e3:.3f} ms/iter  "
              f"accept={acc:.3f}  shape={chain.shape}", flush=True)

    C = np.concatenate(chains, axis=0)
    moved = np.concatenate([np.any(np.diff(c, axis=0) != 0, axis=1) for c in chains])
    acc = float(moved.mean())
    outside = np.any((C < lo) | (C > hi), axis=1)
    frac_out = float(outside.mean())
    percall_iter_ms = float(np.mean(elapsed)) / PILOT_ITERS * 1e3
    per_chain_full_h = percall_iter_ms / 1e3 * FULL_ITERS / 3600
    full_core_h = per_chain_full_h * N_CHAINS

    metrics = dict(spec=tag, family=family, curve=curve, sim=sim, rep=rep,
                   n_chains=N_CHAINS, iters=PILOT_ITERS, seeds=seeds,
                   prior_maxabs=prior_maxabs, wrapper=wmeta,
                   ms_per_iter=percall_iter_ms,
                   ms_per_1000=percall_iter_ms * 1000,
                   implied_full_per_chain_hours=per_chain_full_h,
                   implied_full_run_core_hours=full_core_h,
                   acceptance_rate=acc, sticks=bool(acc < 0.01),
                   frac_outside_box=frac_out,
                   pilot_elapsed_s=elapsed)
    with open(f"{outdir}/pilot_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    with open(f"{outdir}/seeds.json", "w") as fh:
        json.dump(dict(seeds=seeds, scheme="sim*1e5 + rep*100 + chain_idx"), fh, indent=2)

    print(f"\nPILOT {tag}: accept={acc:.3f} ({'STICKS' if acc<0.01 else 'moves'})  "
          f"wall/1000={metrics['ms_per_1000']:.1f} ms  implied full run={full_core_h:.2f} core-h  "
          f"frac_outside_box={frac_out:.3f}", flush=True)


if __name__ == "__main__":
    main()
