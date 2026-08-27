"""distinguish three explanations for the high pooled SD ratios (NN y~20-100).

comparison.csv keys one row per (spec, param); its sd_ratio_ref = pooled.std(ddof=1)/ref_sd,
pooled over the 4 post-burn chains (2,000,000 draws) -- see _s3_stage5.py:88-93. so the figure
points are pooled. here, per run and per parameter:
  (a) pooled ratio            = sd(pool 4 chains)/ref_sd
  (b) within-chain ratio      = sd(chain_c)/ref_sd, median (and range) across the 4 chains
  (3) between-chain fraction  = between_var / pooled_var  (law of total variance = ANOVA under R-hat)
report, per run, median over 31 params of each. read-only on the stored chains.
"""
import os, sys
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from _s2_josh_reference import load_josh_reference

FULL = "results/stage3_emulator_mcmc/full"
SCRATCH = "results/stage3_emulator_mcmc/ref_cache"
BURN = 500_000
SPECS = [("gp", "ratquad", 2, 5), ("nn", "nn_tuned", 2, 4), ("gp", "ratquad", 58, 5),
         ("nn", "nn_tuned", 58, 3), ("gp", "ratquad", 74, 2), ("nn", "nn_tuned", 74, 2)]
CONVSPEC = "gp_ratquad_sim58_rep5"


def main():
    comp = pd.read_csv("results/stage3_emulator_mcmc/comparison.csv")
    refs = {s: np.asarray(load_josh_reference(s, SCRATCH, verbose=False)["X"], np.float64) for s in (2, 58, 74)}
    ref_sd = {s: refs[s].std(0, ddof=1) for s in (2, 58, 74)}
    rows = []
    print(f"{'run':28s} {'conv':4s} {'(a) pooled':>11s} {'(b) within':>11s} "
          f"{'within[min..max]':>18s} {'(3) between-frac':>16s}   reproduces comp.csv?")
    for family, curve, sim, rep in SPECS:
        tag = f"{family}_{curve}_sim{sim}_rep{rep}"
        post = np.stack([np.load(f"{FULL}/{tag}/chain{ci}_full.npy")[BURN:] for ci in range(4)],
                        0).astype(np.float64)                       # (4, n, 31)
        rsd = ref_sd[sim]
        pooled = post.reshape(-1, 31)
        a_ratio = pooled.std(0, ddof=1) / rsd                       # (31,)  pooled
        b_ratio_c = post.std(1, ddof=1) / rsd                       # (4,31) per chain
        b_med = np.median(b_ratio_c, 0)                             # (31,)  median across chains
        b_min = b_ratio_c.min(0); b_max = b_ratio_c.max(0)
        # law of total variance (equal chain sizes): V = within + between
        cmean = post.mean(1); cvar = post.var(1)                    # (4,31) ddof=0
        grand = cmean.mean(0)
        within = cvar.mean(0)                                       # (31,)
        between = ((cmean - grand) ** 2).mean(0)                    # (31,)
        between_frac = between / (within + between)                 # (31,)

        # cross-check (a) vs comparison.csv sd_ratio_ref median
        cc = comp[comp.spec == tag].sd_ratio_ref
        repro = abs(float(np.median(a_ratio)) - float(cc.median())) < 1e-6

        med_a = float(np.median(a_ratio)); med_b = float(np.median(b_med))
        med_bf = float(np.median(between_frac))
        print(f"{tag:28s} {'Y' if tag==CONVSPEC else 'N':4s} {med_a:11.3f} {med_b:11.3f} "
              f"{'['+format(np.median(b_min),'.2f')+'..'+format(np.median(b_max),'.2f')+']':>18s} "
              f"{med_bf:16.3f}   {'yes' if repro else 'NO'}")
        rows.append(dict(spec=tag, sim=sim, family=family, converged=(tag == CONVSPEC),
                         pooled_ratio_median=med_a, within_ratio_median=med_b,
                         within_ratio_min_median=float(np.median(b_min)),
                         within_ratio_max_median=float(np.median(b_max)),
                         between_frac_median=med_bf,
                         pooled_ratio_max=float(a_ratio.max()),
                         within_ratio_median_max=float(np.max(b_med)),
                         between_frac_max=float(between_frac.max())))
        del post, pooled
    out = "results/reference_null_floor/sdratio_decomposition.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nColumns: (a) pooled = comparison.csv value; (b) within = median across 4 chains of "
          f"per-chain SD/ref_SD; between-frac = fraction of pooled variance that is between-chain.")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
