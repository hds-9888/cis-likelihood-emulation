"""layer-1 HM, step 2: simulator pass -> weekly model-prevalence outputs (74/58/2).

over each sim's n10000 pool (data/lhs_train_sim{S}_n10000.csv) it runs the SEIR simulator, takes
the 882-dim model prevalence, and aggregates to 126 weekly targets by the tests-weighted weekly
mean (_hmw_common) — the estimand matching the counts-summed observed target in expectation.
only the aggregated (N,126) is stored, not the raw (N,147,6): 10 MB vs ~5 GB.

at startup it asserts the weekly num_tests denominator equals the n_tests_week column of
targets_sim{S}.csv, proving the output grid is byte-identical to the observed-target grid. the
run is checkpointed (writes every --chunk rows, tmp+rename) and resumes from the first unfilled
row. outputs go to results/hmer_weekly/ (wkprev_sim{S}.npy plus params and meta).

usage:
  python hmw_2_gen_outputs.py --sim 74                 # full 10k pass
  python hmw_2_gen_outputs.py --sim 74 --n 20 --smoke  # smoke: first 20 rows
"""
import argparse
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
from joblib import Parallel, delayed

from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS, N_DAYS, N_STRATA
import _nn_ensemble_common as C
import _hmw_common as H

OUT_DIR = "results/hmer_weekly"
POOL = "data/lhs_train_sim{S}_n{N}.csv"
N_POOL = 10_000

# module-global so the joblib workers pickle it once per worker, not per task
_LP = None
_TESTS = None


def _setup(sim):
    """log_posterior for simulate() + the sim's observed num_tests weights (147,6)."""
    d = pd.read_csv("data/sim_output.csv", dtype={"age": "string"},
                    parse_dates=["date"], index_col=0)
    ds = d[d["sim"] == sim]
    num_tested = ds["num_tests"].to_numpy().reshape((N_DAYS, N_STRATA))
    num_pos = ds["obs_positives"].to_numpy().reshape((N_DAYS, N_STRATA))
    lp = PROBABILISTIC_MODEL_CLASS(model, num_pos, num_tested, PRIORS)
    return lp, num_tested


def _sim_row(params):
    """one forward sim -> 126-vector weekly model prevalence, or NaNs on failure."""
    try:
        result, _theta = _LP.simulate(params, include_log_prior=False, return_theta=True)
        prev = np.asarray(result[1])                      # (147,6) model prevalence
        wk = H.weekly_tests_weighted(prev, _TESTS)        # (21,6), num_tests-weighted
        return H.flatten(wk)
    except Exception:
        return np.full(H.N_TARGETS, np.nan)


def _grid_selfcheck(sim, tests):
    """assert the model weekly grid == the observed-target grid (same N_week)."""
    tgt_path = f"{OUT_DIR}/targets_sim{sim}.csv"
    if not os.path.exists(tgt_path):
        raise SystemExit(f"FATAL: {tgt_path} missing — run hmw_1_build_targets.py first.")
    tg = pd.read_csv(tgt_path)
    # denominator of the tests-weighted mean = weekly summed tests
    _, tstw = H.weekly_counts(np.zeros_like(tests), tests)
    n_week_model = H.flatten(tstw).astype(int)
    n_week_obs = tg["n_tests_week"].to_numpy()
    if not np.array_equal(n_week_model, n_week_obs):
        raise SystemExit(f"FATAL: sim{sim} weekly N_week grid mismatch vs {tgt_path}")
    if list(tg["target"]) != H.target_names():
        raise SystemExit(f"FATAL: sim{sim} target-name order mismatch vs {tgt_path}")
    print(f"  grid OK: weekly N_week + target order match {tgt_path} "
          f"({H.N_TARGETS} targets)", flush=True)


def main():
    global _LP, _TESTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, required=True, choices=[74, 58, 2])
    ap.add_argument("--n", type=int, default=None, help="limit rows (smoke)")
    ap.add_argument("--chunk", type=int, default=1000, help="checkpoint interval")
    ap.add_argument("--smoke", action="store_true", help="write to a _smoke namespace")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    _LP, _TESTS = _setup(args.sim)
    _grid_selfcheck(args.sim, _TESTS)

    pool = pd.read_csv(POOL.format(S=args.sim, N=N_POOL))
    assert list(pool.columns[:C.N_PARAMS]) == C.CANONICAL_PARAMS, "pool param order != canonical"
    X = pool[C.CANONICAL_PARAMS].to_numpy(np.float64)
    if args.n is not None:
        X = X[:args.n]
    N = len(X)

    tag = "_smoke" if args.smoke else ""
    out_npy = f"{OUT_DIR}/wkprev_sim{args.sim}{tag}.npy"
    prog = f"{OUT_DIR}/wkprev_sim{args.sim}{tag}.progress"
    par_csv = f"{OUT_DIR}/wkprev_sim{args.sim}{tag}_params.csv"
    meta_p = f"{OUT_DIR}/wkprev_sim{args.sim}{tag}_meta.json"

    # resume if a checkpoint exists and matches N
    out = np.full((N, H.N_TARGETS), np.nan)
    start = 0
    if os.path.exists(out_npy) and os.path.exists(prog):
        prev = np.load(out_npy)
        if prev.shape == out.shape:
            out = prev
            start = int(open(prog).read().strip())
            print(f"  resuming from row {start}/{N}", flush=True)

    print(f"=== hmw_2 sim={args.sim} N={N} chunk={args.chunk} start={start} ===", flush=True)
    t0 = time.perf_counter()
    for c in range(start, N, args.chunk):
        e = min(c + args.chunk, N)
        res = Parallel(n_jobs=-1, batch_size="auto")(delayed(_sim_row)(r) for r in X[c:e])
        out[c:e] = np.asarray(res)
        np.save(out_npy + ".tmp.npy", out); os.replace(out_npy + ".tmp.npy", out_npy)
        with open(prog + ".tmp", "w") as f: f.write(str(e))
        os.replace(prog + ".tmp", prog)
        dt = time.perf_counter() - t0
        print(f"  rows {c:5d}-{e:5d} done  ({dt:.1f}s, {dt/max(e-start,1)*1000:.2f} ms/row)",
              flush=True)

    n_fail = int(np.isnan(out).any(axis=1).sum())
    pool[C.CANONICAL_PARAMS].iloc[:N].to_csv(par_csv, index=False)
    elapsed = time.perf_counter() - t0
    with open(meta_p, "w") as f:
        json.dump(dict(sim=args.sim, n=N, n_targets=H.N_TARGETS, n_failed=n_fail,
                       chunk=args.chunk, elapsed_s=elapsed, smoke=args.smoke,
                       target_names=H.target_names()), f, indent=2)
    print(f"\nwrote {out_npy}  (N={N}, {H.N_TARGETS} targets, n_failed={n_fail}, {elapsed:.1f}s)")
    print(f"  + {par_csv}  + {meta_p}")
    finite = out[np.isfinite(out).all(axis=1)]
    if len(finite):
        print(f"  weekly model-prev range over finite rows: "
              f"[{finite.min():.4g}, {finite.max():.4g}]")
    if not args.smoke:
        open(f"HMW2_DONE_sim{args.sim}.txt", "w").write("done\n")


if __name__ == "__main__":
    main()
