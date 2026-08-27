"""read-only: does the simulator-version difference displace stage 2's posterior region?

establishes (posterior_displacement.md) that stage 2's evaluation points come from our
full-simulator MCMC posterior (chains_simulator -> true_lmax_sim{S}_josh.csv, verified
real_logpost == our simulator), not Josh's reference posterior. our posterior is tight
(range ~26 nats) but displaced from Josh's (i0 up to +25 sd on sim74) because our fork is a
different simulator version. verdict: stage 2 stands internally; "the posterior" must be
described as our simulator's, not the reference/truth.

writes results/stage2_check/posterior_displacement_per_param.csv. needs Josh's posteriors
pre-filtered to /tmp/josh_post_74_58_2.csv (long-format rows for sims 2/58/74). read-only.
"""
import json
import sys

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
CANON = ([f"pi[{i}]" for i in range(6)] + ["i0", "matrix_modifiers", "psir"]
         + [f"beta[{i}]" for i in range(21)] + ["theta"])


def overlap_coef(a, b):
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    g = np.linspace(lo, hi, 400)
    return float(trap(np.minimum(gaussian_kde(a)(g), gaussian_kde(b)(g)), g))


def main():
    jl = pd.read_csv("/tmp/josh_post_74_58_2.csv", header=None,
                     names=["sim", "iter", "parameter", "value"])
    rows = []
    for S in (74, 58, 2):
        ours = pd.read_csv(f"results/phase3_history_matching/true_lmax_sim{S}_josh.csv")[CANON].to_numpy(float)
        jsub = jl[jl["sim"] == S].pivot(index="iter", columns="parameter", values="value")[CANON].to_numpy(float)
        mu, icov = ours.mean(0), np.linalg.pinv(np.cov(ours.T))
        thr = np.percentile(np.einsum('ij,jk,ik->i', ours - mu, icov, ours - mu), 95)
        josh_in = float((np.einsum('ij,jk,ik->i', jsub - mu, icov, jsub - mu) <= thr).mean())
        for j, p in enumerate(CANON):
            om, osd = ours[:, j].mean(), ours[:, j].std()
            jm, jsd = jsub[:, j].mean(), jsub[:, j].std()
            rows.append(dict(sim=S, param=p, our_mean=om, our_sd=osd, josh_mean=jm, josh_sd=jsd,
                             displacement_sd=(om - jm) / jsd if jsd > 0 else np.nan,
                             overlap_coef=overlap_coef(ours[:, j], jsub[:, j]),
                             josh_frac_in_our_central95=josh_in))
    pd.DataFrame(rows).to_csv("results/stage2_check/posterior_displacement_per_param.csv", index=False)
    print("wrote results/stage2_check/posterior_displacement_per_param.csv")


if __name__ == "__main__":
    main()
