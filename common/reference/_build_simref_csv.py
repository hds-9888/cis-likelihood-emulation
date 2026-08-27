"""simulator-reference -> Josh-format CSV adapter.

user-generated reference, not Josh's. for sims 74, 58, 2, the file written here,
results/phase3_history_matching/true_lmax_sim{S}_josh.csv, is built from our own
simulator-MCMC reference (4 chains x 1,000,000 iterations, converged R-hat ~ 1.0). the
`_josh` suffix is kept only so the existing builder path resolves unchanged; for sims
0, 50, 99 the `_josh.csv` files are Josh's, for 74/58/2 they are user-generated here.

pipeline: per chain drop the first 500,000 (burn-in = half, Josh's convention),
concatenate post-burn, evenly thin to n=10,000; real_logpost =
LogPosteriorBetaBinomial(theta) (log_lik + log_prior) evaluated by the same callable
05_reference_mcmc.py uses. output columns: real_logpost then the 31 canonical params
(pi[0..5], i0, matrix_modifiers, psir, beta[0..20], theta), all finite.

usage: python _build_simref_csv.py --sim S [--n 10000]
"""
import os, sys, time, argparse, warnings

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import *  # PROBABILISTIC_model_CLASS, model, PRIORS, N_DAYS, N_strata

CHAINS_DIR = "chains_simulator"
OUT_DIR = "results/phase3_history_matching"
N_ITER = 1_000_000
BURN = 500_000        # Josh's manuscript convention: drop first 500k
THIN = 100            # Josh's manuscript convention: keep every 100th
N_CHAINS = 4
# per-chain kept count = (N_ITER - BURN) / THIN = 5000; pooled = 4 * 5000 = 20000.
PER_CHAIN_KEPT = (N_ITER - BURN) // THIN
N_OUT = N_CHAINS * PER_CHAIN_KEPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, required=True)
    args = ap.parse_args()
    SIM = args.sim

    print(f"=== simulator-reference → CSV adapter (Josh's convention) ===")
    print(f"  sim={SIM}  burn={BURN}/chain  thin=every {THIN}th  "
          f"per-chain kept={PER_CHAIN_KEPT}  pooled output={N_OUT}")

    # build the same lp used by 05 (scalar-coerced)
    data = pd.read_csv("data/sim_output.csv", dtype={"age":"string"},
                       parse_dates=["date"], index_col=0)
    d = data[data["sim"] == SIM]
    NUM_TESTED = d["num_tests"].values.reshape((N_DAYS, N_STRATA))
    NUM_POSITIVE = d["obs_positives"].values.reshape((N_DAYS, N_STRATA))
    lp_raw = PROBABILISTIC_MODEL_CLASS(model, NUM_POSITIVE, NUM_TESTED, PRIORS)
    param_names = lp_raw.get_param_names()
    assert len(param_names) == lp_raw.n_params == 31

    def call_lp(theta):
        try:
            return float(np.atleast_1d(lp_raw(theta)).flatten()[0])
        except Exception:
            return float("nan")

    # load + per-chain burn + per-chain every-100th thin + stack
    # (Josh's manuscript operation: chain[BURN::THIN] per chain.)
    print(f"\nLoading {N_CHAINS} chains, applying chain[{BURN}::{THIN}] per chain...")
    kept = []
    for c in range(N_CHAINS):
        a = np.load(f"{CHAINS_DIR}/sim{SIM}_chain{c}.npy")
        if a.shape[0] < N_ITER:
            raise ValueError(f"chain {c} too short: shape {a.shape}")
        k = a[BURN::THIN]
        assert k.shape == (PER_CHAIN_KEPT, 31), \
            f"chain {c} unexpected thinned shape {k.shape} (expected {(PER_CHAIN_KEPT, 31)})"
        kept.append(k)
        print(f"  chain {c}: full {a.shape}, kept[{BURN}::{THIN}] {k.shape}")
    X = np.vstack(kept)
    assert X.shape == (N_OUT, 31), f"pooled shape {X.shape} != {(N_OUT, 31)}"
    print(f"\nStacked 4 chains: shape={X.shape}")

    # evaluate simulator log-posterior at every retained state, in parallel
    print(f"\nEvaluating simulator log-posterior at {len(X)} states (parallel)...")
    t0 = time.perf_counter()
    real_logpost = np.asarray(Parallel(n_jobs=-1, verbose=5)(
        delayed(call_lp)(t) for t in X
    ))
    dt = time.perf_counter() - t0
    n_finite = int(np.isfinite(real_logpost).sum())
    print(f"  done in {dt:.1f}s  ({dt/len(X)*1000:.2f} ms/call wall, parallel)")
    print(f"  finite: {n_finite}/{len(X)}")
    if n_finite < len(X):
        raise RuntimeError(f"non-finite real_logpost in {len(X)-n_finite} rows")
    print(f"  real_logpost range: [{real_logpost.min():.1f}, {real_logpost.max():.1f}]")
    print(f"  real_logpost median: {np.median(real_logpost):+.1f}")

    # assemble DataFrame with real_logpost first, then 31 params in canonical order
    df = pd.DataFrame({"real_logpost": real_logpost})
    for j, name in enumerate(param_names):
        df[name] = X[:, j]
    assert list(df.columns) == ["real_logpost"] + list(param_names)
    assert df.shape == (len(X), 32)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = f"{OUT_DIR}/true_lmax_sim{SIM}_josh.csv"
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")
    print(f"  rows = {len(df)}   cols = {len(df.columns)}")
    print(f"  first 6 cols = {list(df.columns)[:6]}")
    print(f"  last 4 cols  = {list(df.columns)[-4:]}")


if __name__ == "__main__":
    main()
