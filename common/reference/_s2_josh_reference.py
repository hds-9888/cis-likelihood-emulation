"""shared loader for the inherited Josh posterior reference (stage-2, switched simulator).

both _s2_build_test_design.py and _s2_post_denom.py import load_josh_reference() so the
Josh-loading + warmup-drop + switched-log-posterior evaluation is defined once and both
scripts see byte-identical draws. the evaluated result is cached to a scratch .npz keyed by
sim so the ~70 s/sim simulator pass runs only once even when both callers ask for it.

Josh's posteriors_combined.csv (long: sim,iteration,parameter,value) does not carry a
log-posterior column, so real_logpost is evaluated under the switched simulator here:
real_logpost = lp(theta) with the sim's observed data loaded. warmup is dropped by the
rule that first identified it: draws whose log-posterior is > WARMUP_NATS below the per-sim
median. the file is read-only and multi-GB — chunk-filtered to the sim with awk, never copied.
"""
import hashlib
import os
import subprocess
import sys

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS, N_DAYS, N_STRATA

JOSH_CSV = ("/rds/project/rds-csoP2nj6Y6Y/jbb50/SEIR_posteriors/"
            "EoE_fixed/posteriors_combined.csv")
WARMUP_NATS = 50.0                       # drop draws > this many nats below the median logpost
CANONICAL_PARAMS = None                  # filled from the model at call time
N_JOBS = 8                               # bounded


def _data_lp(sim, sim_output="data/sim_output.csv"):
    """log_posterior object with the sim's observed data (so lp(theta) = log-posterior)."""
    d = pd.read_csv(sim_output, dtype={"age": "string"}, parse_dates=["date"], index_col=0)
    ds = d[d["sim"] == sim]
    return PROBABILISTIC_MODEL_CLASS(
        model,
        ds["obs_positives"].to_numpy().reshape((N_DAYS, N_STRATA)),
        ds["num_tests"].to_numpy().reshape((N_DAYS, N_STRATA)),
        PRIORS)


def load_josh_reference(sim, scratch_dir, josh_csv=JOSH_CSV, verbose=True):
    """return dict with the retained switched-simulator Josh reference for one sim.

    keys: names, X (n,31 float64), iteration (n,), real_logpost (n,), dropped_iterations,
          n_before, n_after, warmup_nats, median_logpost.
    cached to {scratch_dir}/josh_ref_sim{sim}.npz — deleted by the caller when done.
    """
    lp_names = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS).get_param_names()
    os.makedirs(scratch_dir, exist_ok=True)
    cache = os.path.join(scratch_dir, f"josh_ref_sim{sim}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if verbose:
            print(f"  [josh_ref sim{sim}] loaded cache {cache}  n_after={len(z['X'])}")
        return dict(names=list(z["names"]), X=z["X"], iteration=z["iteration"],
                    real_logpost=z["real_logpost"],
                    dropped_iterations=list(z["dropped_iterations"]),
                    n_before=int(z["n_before"]), n_after=int(z["n_after"]),
                    warmup_nats=float(z["warmup_nats"]),
                    median_logpost=float(z["median_logpost"]))

    # chunk-filter the read-only multi-GB file to this sim (never copy the whole thing)
    filt = os.path.join(scratch_dir, f"josh_long_sim{sim}.csv")
    with open(filt, "w") as fh:
        subprocess.run(["awk", "-F,", f"$1=={sim}{{print $2\",\"$3\",\"$4}}", josh_csv],
                       check=True, stdout=fh)
    long = pd.read_csv(filt, header=None, names=["iteration", "parameter", "value"])
    wide = long.pivot(index="iteration", columns="parameter", values="value")
    assert set(lp_names).issubset(wide.columns), \
        f"sim{sim}: Josh file missing params {set(lp_names) - set(wide.columns)}"
    wide = wide[lp_names]                                    # canonical order
    assert list(wide.columns) == lp_names, f"sim{sim}: param order != canonical"
    iterations = wide.index.to_numpy()
    X = wide.to_numpy(np.float64)
    n_before = len(X)

    lp = _data_lp(sim)
    # serial ~7 ms/eval => ~70 s/sim; avoids pickling the model into workers
    logpost = np.array([float(lp(row)) for row in X], dtype=np.float64)

    med = float(np.median(logpost))
    keep = logpost >= med - WARMUP_NATS
    dropped_iters = [int(i) for i in iterations[~keep]]
    Xk, itk, lpk = X[keep], iterations[keep], logpost[keep]
    if verbose:
        print(f"  [josh_ref sim{sim}] {n_before} draws; median logpost {med:.1f}; "
              f"dropped {int((~keep).sum())} (>{WARMUP_NATS:g} nats below median): "
              f"iterations {dropped_iters}; retained {len(Xk)}")

    np.savez(cache, names=np.asarray(lp_names), X=Xk, iteration=itk, real_logpost=lpk,
             dropped_iterations=np.asarray(dropped_iters, dtype=np.int64),
             n_before=np.asarray(n_before), n_after=np.asarray(len(Xk)),
             warmup_nats=np.asarray(WARMUP_NATS), median_logpost=np.asarray(med))
    os.remove(filt)
    return dict(names=lp_names, X=Xk, iteration=itk, real_logpost=lpk,
                dropped_iterations=dropped_iters, n_before=n_before, n_after=len(Xk),
                warmup_nats=WARMUP_NATS, median_logpost=med)


if __name__ == "__main__":
    sd = sys.argv[1] if len(sys.argv) > 1 else "/tmp/josh_ref_scratch"
    for s in (74, 58, 2):
        r = load_josh_reference(s, sd)
        print(f"sim{s}: n_before={r['n_before']} n_after={r['n_after']} "
              f"dropped={r['dropped_iterations']}")
