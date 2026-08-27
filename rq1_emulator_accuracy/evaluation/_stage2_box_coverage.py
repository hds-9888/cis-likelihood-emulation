"""read-only: are stage 2 evaluation points inside the emulator training box?

establishes (box_coverage.md) that the stage 1/2 box is the 0.5/99.5-percentile prior-draw
envelope (02_make_training_pools.py), and that sim74's posterior sits 100% outside it in i0
(+14 sd) and beta[0] (+7 sd) while sim58 is 89% inside and sim2 70% inside. for sim74 the
stored-prediction error rises with distance outside the box (corr +0.80), and Josh's posterior
i0 is inside the box while ours is outside -> the out-of-box position is caused by the
simulator-version difference. writes results/stage2_check/box_coverage.csv. read-only.
"""
import numpy as np
import pandas as pd

CANON = ([f"pi[{i}]" for i in range(6)] + ["i0", "matrix_modifiers", "psir"]
         + [f"beta[{i}]" for i in range(21)] + ["theta"])


def main():
    rows = []
    for S in (74, 58, 2):
        pool = pd.read_csv(f"data/lhs_train_sim{S}_n10000.csv")[CANON]
        lo, hi = pool.min().to_numpy(), pool.max().to_numpy()
        draws = pd.read_csv(f"results/phase3_history_matching/true_lmax_sim{S}_josh.csv")[CANON].to_numpy(float)
        mean, sd = draws.mean(0), draws.std(0)
        below, above = (draws < lo).mean(0), (draws > hi).mean(0)
        outside = ((draws < lo) | (draws > hi)).mean(0)
        for j, p in enumerate(CANON):
            boxw = hi[j] - lo[j]
            dsd = dbf = np.nan
            if above[j] > 0:
                dsd, dbf = (mean[j] - hi[j]) / sd[j], (mean[j] - hi[j]) / boxw
            elif below[j] > 0:
                dsd, dbf = (lo[j] - mean[j]) / sd[j], (lo[j] - mean[j]) / boxw
            rows.append(dict(sim=S, param=p, box_lo=lo[j], box_hi=hi[j], post_mean=mean[j],
                             post_sd=sd[j], frac_below=below[j], frac_above=above[j],
                             frac_outside=outside[j], dist_to_bound_sd=dsd, dist_to_bound_boxfrac=dbf))
        anyout = ((draws < lo) | (draws > hi)).any(1).mean()
        print(f"sim{S}: {100*anyout:.2f}% of draws outside box in >=1 param")
    pd.DataFrame(rows).to_csv("results/stage2_check/box_coverage.csv", index=False)
    print("wrote results/stage2_check/box_coverage.csv")


if __name__ == "__main__":
    main()
