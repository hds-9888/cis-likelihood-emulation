"""stage 4 (ES): section-4.3 emulator MCMC with the 3000-epoch ES ensembles.

matches the retrained runs exactly (Blake SingleBlockAMGS unmodified; target =
emulator_loglik + exact analytic log_prior): nn_tuned only, sim74 rep2 / sim58
rep3 / sim2 rep4, 4 chains x 1,000,000, burn 500,000, thin -> 20,000, same seed
scheme (sim*1e5 + rep*100 + chain), same start-draw logic. only difference: the
emulator is the ES 3000-epoch ensemble (models/nn_es3000/, via symlinks in
results/nn_es3000/stage3_emulator_mcmc/models/) instead of the retrained 300-epoch one.

chains run in parallel (one process each) so wall ~30 min, not ~100.
writes into results/nn_es3000/stage3_emulator_mcmc/full/<tag>/ — never the original.
"""
import json, os, sys, time
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats as sstats
from joblib import Parallel, delayed

from config import *
from covid19_seir.mcmc.single_block_adapt_mcmc import SingleBlockAMGS
import _s3_pilots as PIL
import _s3_emulator_wrappers as W

N_CHAINS = 4
ITERS = 1_000_000
BURN = 500_000
THIN_TO = 20_000
ES_MODEL_DIR = "results/nn_es3000/stage3_emulator_mcmc/models"
OUTROOT = "results/nn_es3000/stage3_emulator_mcmc/full"
# one task per dataset; nn_tuned only, same (sim,rep) as the retrained §4.3 runs
SPECS = [("nn", "nn_tuned", 74, 2), ("nn", "nn_tuned", 58, 3), ("nn", "nn_tuned", 2, 4)]


def _draw_start(tlp, target):
    start_dict = {k: v.draw_from_prior() for k, v in PRIORS.items()}
    start_dict["psir"] = sstats.norm.rvs(size=1, loc=0.056, scale=0.01)
    start = tlp.param_value_dict_to_array(start_dict)
    for _ in range(20):
        if np.isfinite(target(start)):
            break
        start_dict = {k: v.draw_from_prior() for k, v in PRIORS.items()}
        start_dict["psir"] = sstats.norm.rvs(size=1, loc=0.056, scale=0.01)
        start = tlp.param_value_dict_to_array(start_dict)
    return start


def run_one_chain(sim, rep, ci, outdir):
    """independent process: build its own wrapper + target, run one chain, save it."""
    tlp = PIL.setup(sim)
    loglik, _ = W.build_nn_wrapper(sim, rep, model_dir=ES_MODEL_DIR)

    def log_prior_of(theta):
        return float(np.atleast_1d(tlp.param_array_to_dict(theta)[0])[0])

    class Target:
        def __init__(self): self.n_params = tlp.n_params
        def __call__(self, theta): return loglik(theta) + log_prior_of(theta)
    target = Target()

    seed = sim * 100_000 + rep * 100 + ci
    np.random.seed(seed)
    start = _draw_start(tlp, target)
    t0 = time.perf_counter()
    mcmc = SingleBlockAMGS(target, start, iterations=ITERS)
    mcmc._verbose = False
    chain = np.asarray(mcmc.run())
    dt = time.perf_counter() - t0
    acc = float(np.any(np.diff(chain, axis=0) != 0, axis=1).mean())
    np.save(f"{outdir}/chain{ci}_full.npy", chain.astype(np.float32))
    return dict(ci=ci, seed=int(seed), accept=acc, elapsed=float(dt), shape=list(chain.shape))


def main():
    tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    family, curve, sim, rep = SPECS[tid]
    tag = f"{family}_{curve}_sim{sim}_rep{rep}"
    outdir = f"{OUTROOT}/{tag}"; os.makedirs(outdir, exist_ok=True)
    print(f"=== ES-FULL {tag}  ({N_CHAINS} chains PARALLEL x {ITERS}, burn {BURN}, thin->{THIN_TO}) ===", flush=True)

    # prior reproduction gate (same as _s3_full)
    tlp = PIL.setup(sim)
    d = np.load(f"results/stage2_posterior/test_design_sim{sim}.npz")
    Xchk = np.ascontiguousarray(d["X"], np.float64)
    lp_got = np.array([float(np.atleast_1d(tlp.param_array_to_dict(Xchk[i])[0])[0]) for i in range(len(Xchk))])
    prior_maxabs = float(np.max(np.abs(lp_got - d["log_prior"].astype(np.float64))))
    print(f"  log_prior_of vs npz: max|diff|={prior_maxabs:.3e} {'OK' if prior_maxabs < 1e-6 else 'MISMATCH'}", flush=True)
    if prior_maxabs >= 1e-6:
        sys.exit("FATAL: analytic prior does not reproduce npz log_prior.")
    _, wmeta = W.build_nn_wrapper(sim, rep, model_dir=ES_MODEL_DIR)

    res = Parallel(n_jobs=N_CHAINS, backend="loky")(
        delayed(run_one_chain)(sim, rep, ci, outdir) for ci in range(N_CHAINS))
    res = sorted(res, key=lambda r: r["ci"])
    for r in res:
        print(f"  chain{r['ci']} seed={r['seed']}: {r['elapsed']:.0f}s "
              f"{r['elapsed']/ITERS*1e3:.3f} ms/iter accept={r['accept']:.3f} shape={r['shape']}", flush=True)

    postburn = [np.load(f"{outdir}/chain{r['ci']}_full.npy")[BURN:] for r in res]
    pooled = np.concatenate(postburn, axis=0)
    idx = np.linspace(0, len(pooled) - 1, THIN_TO).round().astype(int)
    np.save(f"{outdir}/posterior_thinned.npy", pooled[idx].astype(np.float64))

    seeds = [r["seed"] for r in res]; accept = [r["accept"] for r in res]; elapsed = [r["elapsed"] for r in res]
    meta = dict(spec=tag, family=family, curve=curve, sim=sim, rep=rep, ensemble="ES_3000epoch",
                n_chains=N_CHAINS, iters=ITERS, burn=BURN, thin_to=THIN_TO,
                seeds=seeds, seed_scheme="sim*1e5 + rep*100 + chain_idx",
                acceptance_per_chain=accept, acceptance_mean=float(np.mean(accept)),
                wall_per_chain_s=elapsed, wall_total_s=float(np.sum(elapsed)),
                wall_wallclock_parallel_s=float(np.max(elapsed)),
                ms_per_iter=float(np.mean(elapsed)) / ITERS * 1e3,
                prior_maxabs=prior_maxabs, wrapper=wmeta,
                thin_indices="np.linspace(0, 2000000-1, 20000).round()")
    json.dump(meta, open(f"{outdir}/run_meta.json", "w"), indent=2, default=float)
    json.dump(dict(seeds=seeds, scheme="sim*1e5 + rep*100 + chain_idx"),
              open(f"{outdir}/seeds.json", "w"), indent=2)
    print(f"ES-FULL {tag} done: accept={np.mean(accept):.3f} "
          f"wallclock~{np.max(elapsed)/60:.1f} min -> {outdir}", flush=True)


if __name__ == "__main__":
    main()
