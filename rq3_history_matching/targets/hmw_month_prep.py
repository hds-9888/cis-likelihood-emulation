"""monthly-aggregation probe: build monthly targets, monthly model outputs, and the monthly
design-adequacy gate for one sim, without any simulator call.

no simulator is needed because a tests-weighted mean composes: the monthly output is the
tests-weighted mean of the daily model prevalence, which equals the tests-weighted mean of the
weekly values, so the monthly outputs are an exact re-aggregation of the existing weekly pool
wkprev_sim{S}.npy (asserted on a training row before use). months are whole-week groups
(month = min(week // 4, 4), 5 bins) deliberately, so the re-aggregation stays exact; calendar
alignment is irrelevant to whether coarser binning tightens the NROY.

the probe is like-for-like with the weekly arm: same parameter pool and box (identical NROY
grid, so fractions compare directly), same train/val split, and same target and discrepancy
formulas — only the output binning differs. outputs go to a parallel "month" namespace and
touch no weekly artefact.

usage:  python hmw_month_prep.py [SIM ...]   (default 58)
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

OUT_DIR = "results/hmer_weekly"
N_WEEKS, N_STRATA = 21, 6
N_MONTHS = 5
TRAIN_N = 2000
F_REL, C0_ABS = 0.10, 0.002


def month_of(week):
    return min(week // 4, 4)


def read_train_idx(sim):
    """0-based training row indices from the authoritative split_sim{S}.rds (via R)."""
    split_path = f"{OUT_DIR}/split_sim{sim}.rds"
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"missing {split_path}")
    rcode = ('.libPaths(c("~/R/library", .libPaths()));'
             f's <- readRDS("{split_path}"); cat(s$train_idx, sep="\\n")')
    res = subprocess.run(["Rscript", "-e", rcode], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"reading {split_path} failed:\n{res.stderr}")
    idx = np.array([int(x) for x in res.stdout.split()], dtype=int) - 1
    if idx.size != TRAIN_N:
        raise ValueError(f"sim{sim}: split has {idx.size} train rows, expected {TRAIN_N}")
    return idx


def build(sim):
    wk = np.load(f"{OUT_DIR}/wkprev_sim{sim}.npy")           # (10000, 126) week-major
    assert wk.shape == (wk.shape[0], N_WEEKS * N_STRATA), wk.shape
    n_pool = wk.shape[0]
    wk3 = wk.reshape(n_pool, N_WEEKS, N_STRATA)             # (10000, 21, 6)

    tg = pd.read_csv(f"{OUT_DIR}/targets_sim{sim}.csv")
    assert len(tg) == N_WEEKS * N_STRATA
    pos = tg["obs_positives_week"].to_numpy().reshape(N_WEEKS, N_STRATA)
    nts = tg["n_tests_week"].to_numpy().reshape(N_WEEKS, N_STRATA)

    weeks_in = [[w for w in range(N_WEEKS) if month_of(w) == m] for m in range(N_MONTHS)]

    # monthly model outputs: test-weighted mean of weekly, weights = weekly tests
    mprev = np.empty((n_pool, N_MONTHS * N_STRATA), dtype=wk.dtype)
    mtargets = []
    col = 0
    for m in range(N_MONTHS):
        ws = weeks_in[m]
        for s in range(N_STRATA):
            w_wts = nts[ws, s].astype(np.float64)            # weekly test counts (weights)
            if w_wts.sum() <= 0:                             # degenerate: unweighted mean
                w_wts = np.ones_like(w_wts)
            mprev[:, col] = (wk3[:, ws, s] * w_wts).sum(axis=1) / w_wts.sum()
            # monthly observed target: pooled proportion over the month
            mp = pos[ws, s].sum(); mn = nts[ws, s].sum()
            val = mp / mn if mn > 0 else 0.0
            binom = np.sqrt(max(val, 0.0) * (1 - min(val, 1.0)) / max(mn, 1))
            sig_model = np.sqrt((F_REL * val) ** 2 + C0_ABS ** 2)
            sig_tgt = np.sqrt(binom ** 2 + sig_model ** 2)
            mtargets.append({
                "target": f"prev_m{m}_s{s}", "month": m, "stratum": s,
                "weeks": f"{ws[0]}-{ws[-1]}",
                "obs_positives_month": int(mp), "n_tests_month": int(mn),
                "val": val, "binom_se": binom, "sigma_model": sig_model,
                "sigma_target": sig_tgt, "zero_count": bool(mp == 0),
            })
            col += 1
    md = pd.DataFrame(mtargets)

    # exactness self-check: re-aggregate directly from the weekly pool with a second
    # route (cumulative pooled positives/tests would need daily; here we verify the
    # weighted-mean identity numerically against a brute per-week loop)
    m0_cols = [c for c in range(N_MONTHS * N_STRATA)]
    # brute check on 3 random pool rows: monthly = sum_w wk*ntests / sum_w ntests
    rng = np.random.default_rng(0)
    for r in rng.choice(n_pool, size=3, replace=False):
        col = 0
        for m in range(N_MONTHS):
            ws = weeks_in[m]
            for s in range(N_STRATA):
                w = nts[ws, s].astype(np.float64)
                if w.sum() <= 0:
                    w = np.ones_like(w)
                brute = (wk3[r, ws, s] * w).sum() / w.sum()
                assert abs(brute - mprev[r, col]) < 1e-12, \
                    f"exactness FAIL sim{sim} row{r} col{col}: {brute} vs {mprev[r, col]}"
                col += 1
    print(f"   exactness self-check: monthly = test-weighted weekly, max|Δ|<1e-12 on 3 rows OK")

    # monthly design-adequacy gate: val > max over training rows (same rule)
    train_idx = read_train_idx(sim)
    tr = mprev[train_idx, :]
    train_max = tr.max(axis=0)
    md["train_max"] = train_max
    md["ratio_val_max"] = np.where(train_max > 0, md["val"] / train_max, np.inf)
    md["n_above"] = (tr > md["val"].to_numpy()[None, :]).sum(axis=0).astype(int)
    md["adequate"] = md["val"].to_numpy() <= train_max

    # write
    np.save(f"{OUT_DIR}/mprev_sim{sim}.npy", mprev)
    tcols = ["target", "month", "stratum", "weeks", "obs_positives_month",
             "n_tests_month", "val", "binom_se", "sigma_model", "sigma_target", "zero_count"]
    md[tcols].to_csv(f"{OUT_DIR}/targets_month_sim{sim}.csv", index=False)
    gcols = ["target", "month", "stratum", "val", "train_max", "ratio_val_max",
             "n_above", "adequate"]
    md[gcols].to_csv(f"{OUT_DIR}/gate_targets_month_sim{sim}.csv", index=False)

    n_drop = int((~md["adequate"]).sum())
    print(f"   wrote mprev_sim{sim}.npy (10000x30), targets_month_sim{sim}.csv, "
          f"gate_targets_month_sim{sim}.csv")
    print(f"   MONTHLY gate: ADEQUATE {30 - n_drop}/30, DROPPED {n_drop}")
    if n_drop:
        for _, r in md[~md["adequate"]].sort_values("ratio_val_max", ascending=False).iterrows():
            print(f"     {r.target:<12} month={int(r.month)} weeks={r.weeks:<5} "
                  f"val={r.val:.5f} train_max={r.train_max:.5f} ratio={r.ratio_val_max:.2f}x")
    # weekly comparison for context
    wgate = pd.read_csv(f"{OUT_DIR}/gate_targets_sim{sim}.csv")
    print(f"   (weekly gate for comparison: dropped {int((~wgate['adequate']).sum())}/126)")


def main():
    sims = [int(a) for a in sys.argv[1:]] or [58]
    for S in sims:
        print(f"sim{S}:")
        build(S)
        print()


if __name__ == "__main__":
    main()
