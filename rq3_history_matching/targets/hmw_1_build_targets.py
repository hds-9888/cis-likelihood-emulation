"""layer-1 HM, step 1: build the 126 weekly observation targets per sim (74/58/2). read-only, no
simulator; from data/sim_output.csv.

per target: val = weekly observed prevalence (counts summed, per _hmw_common); binom_se from the
weekly N; sigma_model = sqrt((0.10*val)^2 + 0.002^2) (the approved discrepancy f=0.10, c0=0.002);
sigma_target = sqrt(binom_se^2 + sigma_model^2). zero_count flags weeks with no positives, where
the binomial SE degenerates and is floored by c0.

these are the hmer targets (val + sigma_target), persisted to
results/hmer_weekly/targets_sim{S}.csv (gitignored; regenerates in seconds).

usage:  python hmw_1_build_targets.py [SIM ...]   (default 74 58 2)
"""
import os
import sys

import numpy as np
import pandas as pd

import _hmw_common as H

F_REL = 0.10      # approved relative model discrepancy
C0_ABS = 0.002    # approved absolute discrepancy floor
OUT_DIR = "results/hmer_weekly"
SIMS_DEFAULT = (74, 58, 2)


def build(sim, d):
    ds = d[d["sim"] == sim]
    assert len(ds) == H.N_DAYS * H.N_STRATA, f"sim{sim}: {len(ds)} rows != 882"
    posw, tstw = H.weekly_counts(ds["obs_positives"].to_numpy(),
                                 ds["num_tests"].to_numpy())
    val = np.divide(posw, tstw, out=np.zeros_like(posw), where=tstw > 0)
    binom_se = np.sqrt(np.clip(val, 0, 1) * (1 - np.clip(val, 0, 1))
                       / np.maximum(tstw, 1))
    sigma_model = np.sqrt((F_REL * val) ** 2 + C0_ABS ** 2)
    sigma_target = np.sqrt(binom_se ** 2 + sigma_model ** 2)
    zero_count = (posw == 0)

    weeks = np.repeat(np.arange(H.N_WEEKS), H.N_STRATA)
    strata = np.tile(np.arange(H.N_STRATA), H.N_WEEKS)
    return pd.DataFrame({
        "target": H.target_names(),
        "week": weeks,
        "stratum": strata,
        "obs_positives_week": H.flatten(posw).astype(int),
        "n_tests_week": H.flatten(tstw).astype(int),
        "val": H.flatten(val),
        "binom_se": H.flatten(binom_se),
        "sigma_model": H.flatten(sigma_model),
        "sigma_target": H.flatten(sigma_target),
        "zero_count": H.flatten(zero_count).astype(bool),
    })


def main():
    sims = [int(a) for a in sys.argv[1:]] or list(SIMS_DEFAULT)
    os.makedirs(OUT_DIR, exist_ok=True)
    d = pd.read_csv("data/sim_output.csv", dtype={"age": "string"},
                    parse_dates=["date"], index_col=0)
    for S in sims:
        df = build(S, d)
        path = f"{OUT_DIR}/targets_sim{S}.csv"
        df.to_csv(path, index=False)
        nz = int(df["zero_count"].sum())
        print(f"sim{S}: wrote {path}  ({len(df)} targets, {nz} zero-count)")
        print(f"   val[min,med,max]      = "
              f"[{df.val.min():.4f}, {df.val.median():.4f}, {df.val.max():.4f}]")
        print(f"   sigma_target[min,med,max] = "
              f"[{df.sigma_target.min():.4f}, {df.sigma_target.median():.4f}, "
              f"{df.sigma_target.max():.4f}]")
        # show the sigma budget at extremes so the discrepancy budget is inspectable
        hi = df.sort_values("val").tail(3)
        lo = df[df.val > 0].sort_values("val").head(3)
        zr = df[df.zero_count].head(3)
        cols = ["target", "n_tests_week", "val", "binom_se", "sigma_model",
                "sigma_target", "zero_count"]
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print("   -- highest-prevalence targets --");  print(hi[cols].to_string(index=False))
            print("   -- lowest positive-prevalence targets --"); print(lo[cols].to_string(index=False))
            if len(zr):
                print("   -- zero-count targets (SE=0, floored by c0=0.002) --")
                print(zr[cols].to_string(index=False))
        print()


if __name__ == "__main__":
    main()
