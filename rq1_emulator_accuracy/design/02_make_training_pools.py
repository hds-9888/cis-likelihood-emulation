"""
phase 2 cache generation: generate LHS training pools for chosen
(sim_num, n) combinations using Josh's synthetic data.

saves cached pools as data/lhs_train_sim<SIM>_n<N>.csv with parameter values
and the corresponding log-likelihood from the full simulator.

usage:
    python generate_phase2_caches.py SIM_NUM N

or from a Slurm job array, set SLURM_ARRAY_task_ID and use the mapping below.
"""
import sys
import os
import time
import warnings

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from pandas import read_csv
from joblib import Parallel, delayed
from scipy.stats import qmc

from config import *

# 1. decide which sim and which size to generate
# map Slurm array index -> (sim, n)
JOB_MAP = [
    (0,  5_000),  (0,  10_000),  (0,  50_000),
    (50, 5_000),  (50, 10_000),  (50, 50_000),
    (99, 5_000),  (99, 10_000),  (99, 50_000),
]

if "SLURM_ARRAY_TASK_ID" in os.environ:
    task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    SIM_NUM, N_TRAIN = JOB_MAP[task_id]
    print(f"Slurm task {task_id}: sim={SIM_NUM}, n={N_TRAIN}")
elif len(sys.argv) >= 3:
    SIM_NUM = int(sys.argv[1])
    N_TRAIN = int(sys.argv[2])
    print(f"Manual: sim={SIM_NUM}, n={N_TRAIN}")
else:
    print("Usage: python generate_phase2_caches.py SIM_NUM N")
    print("   or: set SLURM_ARRAY_TASK_ID")
    sys.exit(1)

# 2. load Josh's synthetic data filtered to chosen sim
print(f"Loading sim_output.csv, filtering to sim={SIM_NUM}")
data = read_csv(
    "data/sim_output.csv",
    dtype={"age": "string"},
    parse_dates=[2],
    index_col=0,
)
data = data[data["sim"] == SIM_NUM]
assert len(data) > 0, f"No rows found for sim={SIM_NUM}"

data_shape = (N_DAYS, N_STRATA)
num_tested = data["num_tests"].values.reshape(data_shape)
num_positive = data["obs_positives"].values.reshape(data_shape)

# 3. set up log_posterior with this sim's data
log_posterior = PROBABILISTIC_MODEL_CLASS(model, num_positive, num_tested, PRIORS)
param_names = log_posterior.get_param_names()
N_PARAMS = len(param_names)
print(f"N_PARAMS = {N_PARAMS}")

# 4. estimate parameter bounds via prior calibration (same as phase 1)
rng = np.random.default_rng(42)
N_CALIBRATION = 10_000
print(f"Estimating parameter bounds from {N_CALIBRATION:,} prior draws...")

calibration_samples = []
for _ in range(N_CALIBRATION):
    param_dict = {k: v.draw_from_prior(random_state=rng) for k, v in PRIORS.items()}
    calibration_samples.append(log_posterior.param_value_dict_to_array(param_dict))
calibration = np.array(calibration_samples)
lower = np.percentile(calibration, 0.5,  axis=0)
upper = np.percentile(calibration, 99.5, axis=0)
print(f"Bounds estimated.")

# 5. check if cache already exists
# optional override (smoke/scratch runs): POOL_out sets the output path. default
# behaviour (env var absent) is unchanged — the production path below.
cache_path = os.environ.get("POOL_OUT", f"data/lhs_train_sim{SIM_NUM}_n{N_TRAIN}.csv")
if os.path.exists(cache_path):
    print(f"Cache already exists at {cache_path}, skipping.")
    print("(Delete the file if you want to regenerate.)")
    sys.exit(0)

# 6. generate LHS training pool
# use a deterministic seed: SIM_NUM*100 + log10(N_TRAIN). avoids collisions.
LHS_SEED = SIM_NUM * 1_000_000 + N_TRAIN
print(f"Generating {N_TRAIN:,} LHS points (seed={LHS_SEED})")

sampler = qmc.LatinHypercube(d=N_PARAMS, seed=LHS_SEED)
X_pool = qmc.scale(sampler.random(n=N_TRAIN), lower, upper)
# optional row cap (smoke runs): POOL_NROWS keeps the first k of the deterministic
# design, so smoke rows are a prefix of the full production design. default: no cap.
if os.environ.get("POOL_NROWS"):
    X_pool = X_pool[: int(os.environ["POOL_NROWS"])]
print(f"X_pool shape: {X_pool.shape}")

# 7a. evaluate log-posterior at every design point (forward sim + lik + prior)
print(f"Evaluating log_posterior at {N_TRAIN:,} points...")
t0 = time.perf_counter()

y_logpost = Parallel(n_jobs=-1, verbose=5, batch_size="auto")(
    delayed(log_posterior)(row) for row in X_pool
)
# LogPosteriorBetaBinomial.__call__ returns scalar + (1,) array (the theta
# log-prior term is a 1-element array) which numpy stacks as (N, 1).
# flatten to (N,) so downstream arithmetic with y_logprior doesn't broadcast.
y_logpost = np.asarray(y_logpost, dtype=float).ravel()

elapsed = time.perf_counter() - t0
print(f"log_posterior done in {elapsed:.1f}s ({elapsed/N_TRAIN*1000:.2f} ms/call)")

# 7b. evaluate analytic log-prior independently (no simulator call)
# uses the same log_prior summand as inside LogPosteriorBetaBinomial.__call__
# (param_array_to_dict returns (log_prior_with_jacobian, param_values)),
# so subtracting it from y_logpost recovers the log-likelihood exactly.
def _logprior(theta_array):
    return float(np.atleast_1d(log_posterior.param_array_to_dict(theta_array)[0])[0])

t0 = time.perf_counter()
y_logprior = np.asarray(Parallel(n_jobs=-1, batch_size="auto")(
    delayed(_logprior)(row) for row in X_pool
), dtype=float).ravel()
print(f"log_prior done in {time.perf_counter()-t0:.1f}s")

y_loglik = y_logpost - y_logprior

# 8. save to CSV — three explicit columns
#   log_posterior  = LogPosteriorBetaBinomial(theta)
#   log_prior      = analytic log-prior with jacobians       (from param_array_to_dict)
#   log_likelihood = log_posterior - log_prior               (recoverable, exact)
df = pd.DataFrame(X_pool, columns=param_names)
df["log_posterior"] = y_logpost
df["log_prior"] = y_logprior
df["log_likelihood"] = y_loglik
df.to_csv(cache_path, index=False)
print(f"Saved to {cache_path}")
print(f"  log_posterior  range: [{y_logpost.min():.1f}, {y_logpost.max():.1f}]")
print(f"  log_prior      range: [{y_logprior.min():.1f}, {y_logprior.max():.1f}]")
print(f"  log_likelihood range: [{y_loglik.min():.1f}, {y_loglik.max():.1f}]")

