"""layer-1 HM: design-adequacy gate on the 126 weekly targets.

a pre-specified, truth-free rule for which weekly targets an emulator built on this training
design may be used for. a target is inadequate when its observed value lies above every model
output the emulator was trained on: the emulator must then extrapolate, where its Bayes-linear
predictive variance saturates at the residual scale u_sigma and cannot express the doubt
extrapolation warrants (hmw_6 confirmed the variance is structurally floored, so no post-hoc
inflation fixes it without tuning to the unknown truth).

it is legitimate, not post-hoc: it reads only the training design's outputs and the observed
data — never the true theta or the implausibility at the truth — so it is computable before any
NROY sweep, unlike a rule chosen after seeing which weeks failed.

criterion (one-sided, upper): adequate iff val <= the max over the training rows (the 2,000-row
fitted split, not the full pool, which would understate extrapolation). only the upper side
gates — weekly prevalence is bounded below by 0 and the design reaches the floor, so a near-zero
observation is interpolation; n_below is reported but does not gate. writes
results/hmer_weekly/gate_targets_sim{S}.csv, consumed by hmw_5_nroy.R via gate=1. TRAIN_N must
match the build (2000, locked).

usage:  python hmw_gate_targets.py [SIM ...]   (default 74 58 2)
"""
import os
import sys

import numpy as np
import pandas as pd

OUT_DIR = "results/hmer_weekly"
SIMS_DEFAULT = (74, 58, 2)
TRAIN_N = 2000          # locked — must equal the build's TRAIN_N (hmw_3)
POOL_N = 10000


# the training support is the 2,000-row split hmw_3 fitted on. R's post-3.6 sample() is
# not reproducible from numpy, so the indices are read from the authoritative
# split_sim{S}.rds (the same object hmw_4/hmw_6 validate against) via a tiny Rscript in
# main() — never re-derived here, which would risk gating against the wrong support.


def build(sim, train_idx, out_pool, tg):
    tr = out_pool[train_idx, :]
    train_min = tr.min(axis=0)
    train_max = tr.max(axis=0)
    train_q99 = np.percentile(tr, 99, axis=0)
    val = tg["val"].to_numpy()
    n_above = (tr > val[None, :]).sum(axis=0)          # training rows exceeding the obs
    n_below = (tr < val[None, :]).sum(axis=0)
    adequate = val <= train_max                        # one-sided upper gate
    ratio = np.where(train_max > 0, val / train_max, np.inf)
    df = pd.DataFrame({
        "target": tg["target"], "week": tg["week"], "stratum": tg["stratum"],
        "val": val, "train_min": train_min, "train_max": train_max,
        "train_q99": train_q99, "ratio_val_max": ratio,
        "n_above": n_above.astype(int), "n_below": n_below.astype(int),
        "adequate": adequate,
    })
    return df


def main():
    sims = [int(a) for a in sys.argv[1:]] or list(SIMS_DEFAULT)

    # authoritative training indices from split_sim{S}.rds, read via R (0-based here)
    import subprocess
    for S in sims:
        split_path = f"{OUT_DIR}/split_sim{S}.rds"
        if not os.path.exists(split_path):
            raise FileNotFoundError(f"missing {split_path}")
        rcode = (
            '.libPaths(c("~/R/library", .libPaths()));'
            f's <- readRDS("{split_path}");'
            'stopifnot(!is.null(s$train_idx), length(s$train_idx) > 0);'
            'cat(s$train_idx, sep="\\n")')
        res = subprocess.run(["Rscript", "-e", rcode], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"reading {split_path} failed:\n{res.stderr}")
        train_idx = np.array([int(x) for x in res.stdout.split()], dtype=int) - 1  # R 1-based
        if train_idx.size != TRAIN_N:
            raise ValueError(
                f"sim{S}: split has {train_idx.size} train rows, expected TRAIN_N={TRAIN_N}")

        out_pool = np.load(f"{OUT_DIR}/wkprev_sim{S}.npy")
        tg = pd.read_csv(f"{OUT_DIR}/targets_sim{S}.csv")
        assert out_pool.shape == (POOL_N, 126), f"sim{S}: pool shape {out_pool.shape}"
        assert len(tg) == 126, f"sim{S}: {len(tg)} targets"

        df = build(S, train_idx, out_pool, tg)
        path = f"{OUT_DIR}/gate_targets_sim{S}.csv"
        df.to_csv(path, index=False)

        n_drop = int((~df["adequate"]).sum())
        print(f"sim{S}: wrote {path}")
        print(f"   TRAIN_N={TRAIN_N} (from split_sim{S}.rds)  ADEQUATE {126 - n_drop}/126  "
              f"DROPPED {n_drop}")
        print(f"   ({int((df['val'] < df['train_min']).sum())} targets below train_min — "
              f"REPORTED, not gated: prevalence floored at 0)")
        if n_drop:
            bad = df[~df["adequate"]].sort_values("ratio_val_max", ascending=False)
            print("   dropped targets (val exceeds every training run):")
            for _, r in bad.iterrows():
                print(f"     {r.target:<14} week={int(r.week):>2}  val={r.val:.5f}  "
                      f"train_max={r.train_max:.5f}  ratio={r.ratio_val_max:.2f}x")
        print()


if __name__ == "__main__":
    main()
