"""credible-interval overlap using the same rule as _s3_ci_table.py:126
   intersect = not (ghi < rlo or rhi < glo)   # equal-tailed 95% (2.5/97.5), any-intersection
against the Blake reference posterior, for:
  (2) GP rational-quadratic on sim 58 (gp_ratquad_sim58_rep5)  -- verify the 2/31 claim
  (1) NN tuned on sim 2, ES 3000-epoch chains (nn_nn_tuned_sim2_rep4, ES dir)
both pooled over the 4 post-burn chains (BURN=500_000). read-only; no refit, no simulator.
writes results/nn_es3000/figures/ci_overlap_check.{csv,md}.
"""
import os, sys
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from _s2_josh_reference import load_josh_reference

BURN = 500_000
QS = (2.5, 97.5)                                       # equal-tailed 95%, as _s3_ci_table QS
NAMES = [str(x) for x in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]
OUT = "results/nn_es3000/figures"; os.makedirs(OUT, exist_ok=True)
SCR = "results/stage3_emulator_mcmc/ref_cache"

CASES = [("GP ratquad sim58 (verify item 2)", 58,
          "results/stage3_emulator_mcmc/full/gp_ratquad_sim58_rep5"),
         ("NN tuned sim2 ES-3000ep (item 1)", 2,
          "results/nn_es3000/stage3_emulator_mcmc/full/nn_nn_tuned_sim2_rep4")]


def pooled(full_dir):
    return np.stack([np.load(f"{full_dir}/chain{c}_full.npy")[BURN:] for c in range(4)],
                    0).reshape(-1, 31).astype(np.float64)


def main():
    allrows, summary = [], []
    for label, sim, fd in CASES:
        ref = np.asarray(load_josh_reference(sim, SCR, verbose=False)["X"], np.float64)
        mc = pooled(fd)
        nonint = []
        for p, nm in enumerate(NAMES):
            glo, ghi = np.percentile(mc[:, p], QS)
            rlo, rhi = np.percentile(ref[:, p], QS)
            intersect = not (ghi < rlo or rhi < glo)          # _s3_ci_table.py:126
            allrows.append(dict(case=label, sim=sim, param=nm, intersect=bool(intersect),
                                emu_lo=glo, emu_hi=ghi, ref_lo=rlo, ref_hi=rhi))
            if not intersect:
                nonint.append(nm)
        n_int = 31 - len(nonint)
        summary.append(dict(case=label, sim=sim, emu_draws=mc.shape[0], ref_draws=ref.shape[0],
                            n_overlap=n_int, n_nonoverlap=len(nonint), nonoverlap=";".join(nonint)))
        print(f"{label}: {n_int}/31 overlap; NON-overlap ({len(nonint)}): {nonint}", flush=True)
    pd.DataFrame(allrows).to_csv(f"{OUT}/ci_overlap_check.csv", index=False)
    sdf = pd.DataFrame(summary); sdf.to_csv(f"{OUT}/ci_overlap_check_summary.csv", index=False)
    print("\n" + sdf.to_string(index=False), flush=True)
    print(f"\nwrote {OUT}/ci_overlap_check.csv + _summary.csv", flush=True)


if __name__ == "__main__":
    main()
