"""step 3.17 completion: max switched-simulator log-posterior over the wave-2 pools, to add
to the best-known-point comparison (the earlier pass covered the stage-1/wave-1 10k pool + truth
+ Josh's draws, not the NROY-concentrated wave-2 pool). read-only. evaluates lp(theta) at the
10,000 wave-2 design points per sim (~70 s/sim). writes results/version_switch/w2_pool_logpost.csv."""
import os
import sys

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS
from _s2_josh_reference import _data_lp

CANON = ([f"pi[{i}]" for i in range(6)] + ["i0", "matrix_modifiers", "psir"]
         + [f"beta[{i}]" for i in range(21)] + ["theta"])
JOSH_MAX = {74: -2180.701515, 58: -1550.407790, 2: -881.445068}   # from ref_provenance_dist.csv

rows = []
for S in (74, 58, 2):
    par = pd.read_csv(f"results/hmer_weekly/wkprev_wave2_sim{S}_params.csv")
    assert list(par.columns) == CANON, f"sim{S}: wave-2 param order != canonical"
    X = par.to_numpy(np.float64)
    lp = _data_lp(S)
    logpost = np.array([float(lp(r)) for r in X], dtype=np.float64)
    mx = float(logpost.max()); jm = JOSH_MAX[S]
    print(f"sim{S}: wave-2 pool n={len(X)}  logpost[min,med,max]=[{logpost.min():.1f},"
          f"{np.median(logpost):.1f},{mx:.1f}]  josh_max={jm:.1f}  w2max-josh={mx-jm:+.1f} nats")
    rows.append(dict(sim=S, n=len(X), w2_logpost_min=float(logpost.min()),
                     w2_logpost_med=float(np.median(logpost)), w2_logpost_max=mx,
                     josh_max=jm, w2max_minus_josh=mx - jm))
pd.DataFrame(rows).to_csv("results/version_switch/w2_pool_logpost.csv", index=False)
print("wrote results/version_switch/w2_pool_logpost.csv")
