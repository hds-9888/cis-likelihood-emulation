"""stage 4 — full emulator-MCMC runs for one selected emulator (array task 0..5).

Blake et al.'s SingleBlockAMGS is used unmodified; only the log-likelihood is the
emulator. target = emulator_loglik(theta) + exact analytic log_prior(theta).

  4 independent chains x 1,000,000 iterations (seeds recorded, deterministic)
  first 500,000 of each chain discarded as burn-in
  post-burn pooled across the 4 chains (2,000,000) and evenly thinned to 20,000
  priors unchanged and evaluated exactly (verified vs npz log_prior)
  chains run sequentially, sharing one warmed wrapper (GP Cholesky warmed once)

saves under results/stage3_emulator_mcmc/full/<spec>/:
  chain{0..3}_full.npy (float32), posterior_thinned.npy (20000x31, float64),
  seeds.json, run_meta.json (acceptance per chain, wall-clock, thinning indices spec).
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

from config import *
from covid19_seir.mcmc.single_block_adapt_mcmc import SingleBlockAMGS

import nn_learning_curve as NLC
import _s3_emulator_wrappers as W
import _s3_pilots as PIL          # reuse SPECS, setup, build_wrapper

N_CHAINS = 4
ITERS = 1_000_000
BURN = 500_000
THIN_TO = 20_000
OUTROOT = "results/stage3_emulator_mcmc/full"


def main():
    tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    family, curve, sim, rep = PIL.SPECS[tid]
    tag = f"{family}_{curve}_sim{sim}_rep{rep}"
    outdir = f"{OUTROOT}/{tag}"; os.makedirs(outdir, exist_ok=True)
    print(f"=== FULL {tag}  ({N_CHAINS} chains x {ITERS}, burn {BURN}, thin->{THIN_TO}) ===", flush=True)

    tlp = PIL.setup(sim)
    N_PARAMS = tlp.n_params

    def log_prior_of(theta):
        return float(np.atleast_1d(tlp.param_array_to_dict(theta)[0])[0])

    d = np.load(f"results/stage2_posterior/test_design_sim{sim}.npz")
    Xchk = np.ascontiguousarray(d["X"], np.float64)
    prior_maxabs = float(np.max(np.abs(
        np.array([log_prior_of(Xchk[i]) for i in range(len(Xchk))]) - d["log_prior"].astype(np.float64))))
    print(f"  log_prior_of vs npz: max|diff|={prior_maxabs:.3e} "
          f"{'OK' if prior_maxabs < 1e-6 else 'MISMATCH'}", flush=True)
    if prior_maxabs >= 1e-6:
        sys.exit("FATAL: analytic prior does not reproduce npz log_prior.")

    loglik, wmeta = PIL.build_wrapper(family, curve, sim, rep)

    class EmulatorTarget:
        def __init__(self): self.n_params = N_PARAMS
        def __call__(self, theta): return loglik(theta) + log_prior_of(theta)
    target = EmulatorTarget()

    seeds, accept, elapsed, postburn = [], [], [], []
    for ci in range(N_CHAINS):
        seed = sim * 100_000 + rep * 100 + ci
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
        mcmc = SingleBlockAMGS(target, start, iterations=ITERS)
        mcmc._verbose = False
        chain = np.asarray(mcmc.run())
        dt = time.perf_counter() - t0
        elapsed.append(dt)
        acc = float(np.any(np.diff(chain, axis=0) != 0, axis=1).mean())
        accept.append(acc)
        np.save(f"{outdir}/chain{ci}_full.npy", chain.astype(np.float32))
        postburn.append(chain[BURN:])
        print(f"  chain{ci} seed={seed}: {dt:.0f}s  {dt/ITERS*1e3:.3f} ms/iter  "
              f"accept={acc:.3f}  shape={chain.shape}", flush=True)

    pooled = np.concatenate(postburn, axis=0)               # (2,000,000, 31)
    idx = np.linspace(0, len(pooled) - 1, THIN_TO).round().astype(int)
    thinned = pooled[idx]                                    # (20,000, 31)
    np.save(f"{outdir}/posterior_thinned.npy", thinned.astype(np.float64))

    meta = dict(spec=tag, family=family, curve=curve, sim=sim, rep=rep,
                n_chains=N_CHAINS, iters=ITERS, burn=BURN, thin_to=THIN_TO,
                seeds=seeds, seed_scheme="sim*1e5 + rep*100 + chain_idx",
                acceptance_per_chain=accept, acceptance_mean=float(np.mean(accept)),
                wall_per_chain_s=elapsed, wall_total_s=float(np.sum(elapsed)),
                ms_per_iter=float(np.mean(elapsed)) / ITERS * 1e3,
                prior_maxabs=prior_maxabs, wrapper=wmeta,
                thin_indices="np.linspace(0, 2000000-1, 20000).round()")
    with open(f"{outdir}/run_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    with open(f"{outdir}/seeds.json", "w") as fh:
        json.dump(dict(seeds=seeds, scheme="sim*1e5 + rep*100 + chain_idx"), fh, indent=2)
    print(f"\nFULL {tag} done: accept={np.mean(accept):.3f}  "
          f"wall={np.sum(elapsed)/3600:.2f} core-h  thinned={thinned.shape} -> {outdir}", flush=True)


if __name__ == "__main__":
    main()
