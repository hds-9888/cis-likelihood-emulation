"""stage 1: build and persist the stage-2 posterior-region test design (sims 74/58/2).

test points are subsampled from the true-posterior draws, not a bounding-box LHS: the
posterior is a thin correlated manifold in 31D, so a box-LHS scores points the sampler
never visits (_s2_boxlhs_check.py: the tightest box spans a log-lik range ~2,000-3,000x
wider than the draws). the subsample is a seeded choice without replacement (not
systematic thinning, which could alias with the draws' chain-block structure), then sorted
so the persisted first row — which the sha gate keys on — is deterministic.

the CSV stores log-posterior; the emulators predict log-likelihood, so the target is
real_logpost - analytic_log_prior(theta) (the prior is analytic, no simulator call). a
sha256 of the first row's params gates every later run against this design.
"""
import argparse
import hashlib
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

STAGE2_SUBSAMPLE_SEED = 88_888_888   # fixed, documented; distinct from the
                                     # prior-box test seed (99,999,999)
N_TEST = 1000
SIMS = (74, 58, 2)
OUT_DIR = "results/stage2_posterior"

# --source true_lmax : original behaviour — our simulator-MCMC reference
#   results/phase3_history_matching/true_lmax_sim{S}_josh.csv (20,000 draws, fork-version).
# --source josh      : inherited Josh posteriors under the switched simulator. real_logpost
#   is evaluated (Josh's file has none) and warmup is dropped; see _s2_josh_reference.py.
# everything downstream (subsample seed, N_TEST, canonical assertion, sha gate, npz/csv/gate
# outputs) is identical across the two sources.
DEFAULT_SCRATCH = "results/stage2_posterior/scratch"


def main(source="true_lmax", scratch_dir=DEFAULT_SCRATCH):
    os.makedirs(OUT_DIR, exist_ok=True)
    # params/prior only: no data needed for the analytic prior
    lp = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS)
    names = lp.get_param_names()

    def logprior(theta):
        return float(np.atleast_1d(lp.param_array_to_dict(theta)[0])[0])

    gate_lines = []
    for S in SIMS:
        if source == "true_lmax":
            src = f"results/phase3_history_matching/true_lmax_sim{S}_josh.csv"
            draws = pd.read_csv(src)
            assert len(draws) == 20000, f"{src}: expected 20000 draws, got {len(draws)}"
            # column order already verified == lp.get_param_names() == canonical_PARAMS
            assert [c for c in draws.columns if c != "real_logpost"] == names, \
                f"{src}: param column order does not match the model's"
            X_all = draws[names].to_numpy(np.float64)
            lpost_all = draws["real_logpost"].to_numpy(np.float64)
            n_src = len(draws)
        else:  # josh — inherited posteriors; real_logpost evaluated under switched sim
            ref = load_josh_reference(S, scratch_dir)
            assert ref["names"] == names, f"sim{S}: josh param order != model's"
            X_all = ref["X"]
            lpost_all = ref["real_logpost"]
            n_src = ref["n_after"]
            print(f"sim {S}: josh source — {ref['n_before']} draws; dropped warmup "
                  f"iterations {ref['dropped_iterations']} (>{ref['warmup_nats']:g} nats "
                  f"below median); retained {ref['n_after']}")

        # analytic log-prior over all 20,000 -> full-set log-lik (for the range check)
        lprior_all = np.asarray(Parallel(n_jobs=-1)(
            delayed(logprior)(t) for t in X_all))
        ll_all = lpost_all - lprior_all
        full_range = float(ll_all.max() - ll_all.min())

        # subsample: seeded choice without replacement, then sort (see docstring)
        rng = np.random.default_rng(STAGE2_SUBSAMPLE_SEED)
        idx = np.sort(rng.choice(len(X_all), size=N_TEST, replace=False))
        assert len(np.unique(idx)) == N_TEST

        X = X_all[idx]
        lpost = lpost_all[idx]
        lprior = lprior_all[idx]
        ll = ll_all[idx]
        sub_range = float(ll.max() - ll.min())

        # sha gate on the first row's 31 params (float64), prior-box convention.
        # X is the authoritative float64 array; the .npz below round-trips it
        # bit-losslessly, so this sha re-asserts on load. (the CSV does not: to_csv
        # is lossy -> sim58's first row lost a bit, crashing 31424393's gate. the
        # CSV is now written for humans only; the .npz is authoritative.)
        sha = hashlib.sha256(X[0].tobytes()).hexdigest()[:16]

        # authoritative, bit-lossless: the harness loads + hashes this, not the CSV.
        npz_path = f"{OUT_DIR}/test_design_sim{S}.npz"
        np.savez(npz_path,
                 X=X,                                   # float64 (1000,31), exact
                 names=np.asarray(names),               # canonical param order
                 real_logpost=lpost, log_prior=lprior, log_likelihood=ll,
                 test_sha=np.asarray(sha),
                 subsample_seed=np.asarray(STAGE2_SUBSAMPLE_SEED),
                 idx=idx)                               # the chosen 1000 indices

        out = pd.DataFrame(X, columns=names)
        out["real_logpost"] = lpost
        out["log_prior"] = lprior
        out["log_likelihood"] = ll
        out["test_sha"] = sha
        path = f"{OUT_DIR}/test_design_sim{S}.csv"        # human-readable, non-authoritative
        out.to_csv(path, index=False)

        # chain-balance sanity check — only meaningful for the true_lmax reference,
        # whose 20,000 rows are chain-blocked (4 x 5000). Josh's inherited draws are a
        # single thinned chain, so the block statistic does not apply.
        blocks = ([int(((idx >= c * 5000) & (idx < (c + 1) * 5000)).sum()) for c in range(4)]
                  if source == "true_lmax" else "n/a (single thinned chain)")

        # verify the .npz round-trips X bit-for-bit and the gate re-asserts on it
        chk = np.load(npz_path, allow_pickle=False)
        assert np.array_equal(chk["X"], X), f"sim{S}: npz X not bit-identical"
        assert hashlib.sha256(chk["X"][0].tobytes()).hexdigest()[:16] == sha, \
            f"sim{S}: npz sha gate does not re-assert"

        print(f"sim {S}: subsample N={N_TEST} of {n_src}  sha={sha}")
        print(f"   log-lik range: subsample = {sub_range:.2f} nats   "
              f"full-set(n={n_src}) = {full_range:.2f} nats   "
              f"(subsample/full = {sub_range/full_range:.3f})")
        print(f"   log-lik [min,max]: subsample [{ll.min():.1f}, {ll.max():.1f}]   "
              f"full [{ll_all.min():.1f}, {ll_all.max():.1f}]")
        print(f"   chain balance (draws per chain block, expect ~250 each): {blocks}")
        print(f"   wrote {npz_path} (authoritative) + {path} (readable)")
        gate_lines.append(f"sim{S},{sha},{N_TEST},{sub_range:.6f},{full_range:.6f}")

    gate = f"{OUT_DIR}/test_design_gate.txt"
    with open(gate, "w") as f:
        f.write("# Stage-2 posterior test design gate\n")
        f.write(f"# subsample seed = {STAGE2_SUBSAMPLE_SEED}, method = "
                f"default_rng(seed).choice(20000, 1000, replace=False), sorted\n")
        f.write("# sim,test_sha(first-row 31 params, float64, sha256[:16]),n_test,"
                "subsample_loglik_range,full20k_loglik_range\n")
        f.write("\n".join(gate_lines) + "\n")
    print(f"\nwrote {gate}")
    open("S2_DESIGN_DONE.txt", "w").write("done\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["true_lmax", "josh"], default="true_lmax",
                    help="true_lmax = original fork reference; josh = inherited posteriors "
                         "under the switched simulator")
    ap.add_argument("--scratch-dir", default=DEFAULT_SCRATCH,
                    help="scratch for the josh_ref cache (josh source only)")
    a = ap.parse_args()
    main(source=a.source, scratch_dir=a.scratch_dir)
