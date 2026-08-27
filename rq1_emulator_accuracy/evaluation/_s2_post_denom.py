"""persist the fixed per-sim stage-2 posterior NRMSE denominator: the log-likelihood range
over all 20,000 reference posterior draws (a property of the posterior), while scoring uses
the 1,000-point sha-gated subsample.

the subsample's own range is differentially narrower across sims (0.94/0.81/0.68 of the
full range for 74/58/2) because a range is an extremum statistic that a 5% subsample misses
unevenly; using it would distort the cross-sim comparison, not merely inflate it uniformly.
the full-20k range mirrors the prior-box treatment: one fixed per-sim denominator, computed
once and shared by every emulator.
"""
import argparse
import os
import sys

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS
from _s2_josh_reference import load_josh_reference

SIMS = (74, 58, 2)
OUT_DIR = "results/stage2_posterior"
DEFAULT_SCRATCH = "results/stage2_posterior/scratch"
NOTE = ("denominator computed on ALL {N} reference posterior draws ({SRC}); "
        "scoring uses the 1000-point sha-gated subsample design "
        "(test_design_sim{S}.csv). Fixed per-sim, shared by every emulator.")


def main(source="true_lmax", scratch_dir=DEFAULT_SCRATCH):
    os.makedirs(OUT_DIR, exist_ok=True)
    lp = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS)
    names = lp.get_param_names()

    def logprior(t):
        return float(np.atleast_1d(lp.param_array_to_dict(t)[0])[0])

    gate = pd.read_csv(f"{OUT_DIR}/test_design_gate.txt", comment="#", header=None,
                       names=["sim", "test_sha", "n_test", "sub_range", "full_range"])
    gate["sim_num"] = gate["sim"].str.replace("sim", "").astype(int)

    rows = []
    for S in SIMS:
        if source == "true_lmax":
            draws = pd.read_csv(f"results/phase3_history_matching/true_lmax_sim{S}_josh.csv")
            X = draws[names].to_numpy(np.float64)
            lpost = draws["real_logpost"].to_numpy(np.float64)
        else:  # josh — same retained set the builder used (cached, no second sim pass)
            ref = load_josh_reference(S, scratch_dir)
            assert ref["names"] == names, f"sim{S}: josh param order != model's"
            X = ref["X"]
            lpost = ref["real_logpost"]
        lprior = np.asarray(Parallel(n_jobs=-1)(delayed(logprior)(t) for t in X))
        ll64 = lpost - lprior                      # float64
        ll32 = ll64.astype(np.float32)             # prior-box casts targets to float32
        d64 = float(ll64.max() - ll64.min())
        d32 = float(ll32.max() - ll32.min())

        g = gate[gate.sim_num == S].iloc[0]
        sub_rng = float(g["sub_range"])
        rows.append(dict(
            sim=S,
            n_draws_used=len(X),
            post_nrmse_denom=d64,
            denom_expr="max_minus_min",
            denom_dtype="float64",
            post_denom_float32_variant=d32,
            subsample_loglik_range=sub_rng,
            subsample_over_full=sub_rng / d64,
            n_test_scored=int(g["n_test"]),
            test_sha=str(g["test_sha"]),
            note=NOTE.format(N=len(X), SRC=source, S=S),
        ))
        print(f"sim {S}: post_nrmse_denom(full-set n={len(X)}, float64) = {d64!r}")
        print(f"         float32 variant = {d32!r}   (|diff| = {abs(d64-d32):.3e})")
        print(f"         subsample range = {sub_rng:.6f}  ({sub_rng/d64:.3f} of full)")

    df = pd.DataFrame(rows)
    out = f"{OUT_DIR}/post_nrmse_denom.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")
    open("S2_DENOM_DONE.txt", "w").write("done\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["true_lmax", "josh"], default="true_lmax")
    ap.add_argument("--scratch-dir", default=DEFAULT_SCRATCH)
    a = ap.parse_args()
    main(source=a.source, scratch_dir=a.scratch_dir)
