#!/usr/bin/env python3
"""measure the cost of a single log-likelihood evaluation, comparably between the ONS SRS and
an external machine.

two modes: latency times each evaluation individually, single-threaded (the like-for-like
number, small N); throughput times N evaluations under whatever parallelism the machine
offers, recording core count (the realistic workflow cost). both read parameter vectors from
a CSV so the same points are evaluated in both environments; the data file comes from
CIS_DATA_FILE (default data/sim_output.csv).

the JSON output contains only timings and environment metadata — no data or parameter
values — so it is straightforward to request as an SRS output.

examples
--------
  # like-for-like single-evaluation latency (run in both environments)
  python 39_timing_harness.py --mode latency --params data/lhs_train_sim0_n5000.csv \
      --n 30 --out timing_latency.json

  # realistic throughput at full parallelism
  python 39_timing_harness.py --mode throughput --params data/lhs_train_sim0_n5000.csv \
      --n 10000 --out timing_throughput.json
"""

import argparse
import os
import sys

# thread pinning must happen before numpy / scipy are imported, or the BLAS
# backends will already have chosen their thread counts.
_p = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
_p.add_argument("--mode", choices=["latency", "throughput"], default="latency",
                help="latency = single-threaded per-call timing; "
                     "throughput = N calls at full parallelism")
_p.add_argument("--params", required=True,
                help="CSV of parameter vectors (e.g. a pool written by 02)")
_p.add_argument("--n", type=int, default=30,
                help="number of evaluations (latency: 20-50; throughput: e.g. 10000)")
_p.add_argument("--jobs", type=int, default=None,
                help="joblib n_jobs for throughput mode (default: -1, all cores)")
_p.add_argument("--sim", type=int, default=None,
                help="sim number to filter the data on (synthetic data only; "
                     "omit for real data with no 'sim' column)")
_p.add_argument("--warmup", type=int, default=2,
                help="untimed warm-up evaluations before timing (latency mode)")
_p.add_argument("--out", default="timing_result.json", help="output JSON path")
_p.add_argument("--label", default="", help="free-text label for the run environment")
args = _p.parse_args()

if args.mode == "latency":
    # force everything single-threaded so the number is a true per-call latency.
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import json          # noqa: E402
import platform      # noqa: E402
import statistics    # noqa: E402
import time          # noqa: E402

import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
import scipy                             # noqa: E402
import joblib                            # noqa: E402
from joblib import Parallel, delayed     # noqa: E402

# build the log-posterior exactly as 02_make_training_pools.py does
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
from config import *  # noqa: E402,F401,F403

CIS_DATA_FILE = os.environ.get("CIS_DATA_FILE", "data/sim_output.csv")
print(f"Loading {CIS_DATA_FILE}")
data = pd.read_csv(CIS_DATA_FILE, dtype={"age": "string"},
                   parse_dates=[2], index_col=0)

if args.sim is not None:
    if "sim" not in data.columns:
        sys.exit("ERROR: --sim given but the data file has no 'sim' column.")
    data = data[data["sim"] == args.sim]
elif "sim" in data.columns:
    sims = sorted(data["sim"].unique())
    if len(sims) > 1:
        sys.exit(f"ERROR: data has {len(sims)} sims; pass --sim to select one.")

shape = (N_DAYS, N_STRATA)  # noqa: F405
num_tested = data["num_tests"].values.reshape(shape)
num_positive = data["obs_positives"].values.reshape(shape)
log_posterior = PROBABILISTIC_MODEL_CLASS(  # noqa: F405
    model, num_positive, num_tested, PRIORS)  # noqa: F405
param_names = log_posterior.get_param_names()
print(f"Model ready: {len(param_names)} parameters, data shape {shape}")

# load the same parameter vectors in both environments
pool = pd.read_csv(args.params)
missing = [c for c in param_names if c not in pool.columns]
if missing:
    sys.exit(f"ERROR: --params CSV is missing parameter columns: {missing[:5]}")
if len(pool) < args.n:
    sys.exit(f"ERROR: --params CSV has {len(pool)} rows, need {args.n}.")

X = pool[param_names].values.astype(np.float64)[: args.n]
print(f"Evaluating {args.n} parameter vectors from {args.params}")

# timing
record = {
    "label": args.label,
    "mode": args.mode,
    "n_evaluations": int(args.n),
    "params_file": os.path.basename(args.params),
    "data_file": os.path.basename(CIS_DATA_FILE),
    "sim": args.sim,
    "n_params": len(param_names),
    "environment": {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
        "thread_env": {v: os.environ.get(v)
                       for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                 "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT")},
    },
}

if args.mode == "latency":
    for i in range(min(args.warmup, len(X))):
        log_posterior(X[i])            # untimed warm-up (imports, JIT, caches)

    times = []
    for i, row in enumerate(X, start=1):
        t0 = time.perf_counter()
        val = log_posterior(row)
        dt = time.perf_counter() - t0
        times.append(dt)
        finite = bool(np.isfinite(np.atleast_1d(val)).all())
        print(f"  [{i:>4}/{args.n}] {dt:8.3f} s   finite={finite}")

    record["n_jobs"] = 1
    record["warmup_evaluations"] = int(args.warmup)
    record["per_call_seconds"] = {
        "mean": statistics.fmean(times),
        "median": statistics.median(times),
        "min": min(times),
        "max": max(times),
        "stdev": statistics.stdev(times) if len(times) > 1 else 0.0,
    }
    record["total_wall_seconds"] = sum(times)
    s = record["per_call_seconds"]
    print(f"\nSINGLE-THREADED LATENCY over {args.n} evaluations")
    print(f"  median  {s['median']:.3f} s/call")
    print(f"  mean    {s['mean']:.3f} s/call  (sd {s['stdev']:.3f})")
    print(f"  range   {s['min']:.3f} - {s['max']:.3f} s")

else:
    n_jobs = args.jobs if args.jobs is not None else -1
    t0 = time.perf_counter()
    vals = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(log_posterior)(row) for row in X)
    wall = time.perf_counter() - t0
    vals = np.asarray(vals, dtype=float).ravel()

    record["n_jobs"] = n_jobs
    record["total_wall_seconds"] = wall
    record["throughput_per_second"] = args.n / wall
    record["seconds_per_call_apparent"] = wall / args.n
    record["n_finite"] = int(np.isfinite(vals).sum())
    print(f"\nTHROUGHPUT over {args.n} evaluations")
    print(f"  n_jobs requested   {n_jobs}   (cpu_count = {os.cpu_count()})")
    print(f"  total wall-clock   {wall:.1f} s  ({wall/3600:.2f} h)")
    print(f"  apparent per call  {wall/args.n*1000:.1f} ms")
    print(f"  throughput         {args.n/wall:.2f} evaluations/s")
    print("  NOTE: 'apparent per call' is throughput under parallelism, "
          "NOT single-call latency.")

with open(args.out, "w") as fh:
    json.dump(record, fh, indent=2)
print(f"\nWritten: {args.out}")
