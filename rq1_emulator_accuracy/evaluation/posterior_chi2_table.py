"""posterior-region accuracy table (delta chi-squared) from the current per-draw preds in
results/stage2_posterior/preds/ (submodule bc75907) — the same files the Bevins KL analysis
used; forkversion_archive/ is not read.

conventions (match the write-up):
  delta      = pred_loglik - target_loglik        (emulator - simulator)
  delta_chi2 = -2 * delta;  positive => emulator assigns lower likelihood.

degrees of freedom: n_dof = 882 - 31 = 851. dL and dI are params.FixedParam (length 0),
fixed constants that consume no degree of freedom, so the subtrahend is 31, not the 33 the
full model lists.

per-rep values (median/min/max across the 5 reps) are primary. the pooled figure over 5,000
concatenated draws is reported separately: pooling mixes 5 different emulators (the
LHS-design reps), so its spread includes between-design variation and is not per-emulator.
"""
import glob
import os
import re

import numpy as np
import pandas as pd

PREDS = "results/stage2_posterior/preds"
S2 = "results/stage2_posterior"
OUT = "results/posterior_chi2_table.csv"
N_DATA = 882
N_FREE = 31
N_DOF = N_DATA - N_FREE                      # 851
# posterior log-likelihood range per sim (nats); from kl_divergence.csv post_denom_nats
POST_DENOM = {74: 30.810433891343564, 58: 39.94052779800268, 2: 16.40078464997248}


def cell_stats(delta):
    """all reported quantities for one delta vector (population moments, ddof=0)."""
    dchi2 = -2.0 * delta
    return dict(
        n_draws=len(delta),
        mean_delta_chi2=float(np.mean(dchi2)),
        mean_delta_chi2_per_dof=float(np.mean(dchi2)) / N_DOF,
        rms_delta_chi2=float(np.sqrt(np.mean(dchi2**2))),
        sd_delta_chi2=float(np.std(dchi2)),
        max_abs_delta_chi2=float(np.max(np.abs(dchi2))),
        mean_delta=float(np.mean(delta)),
        sd_delta=float(np.std(delta)),
    )


def main():
    # gather preds only (authoritative set)
    triples = {}
    for p in sorted(glob.glob(f"{PREDS}/*.csv")):
        m = re.match(r"^(gp|nn)_(.+)_sim(\d+)_rep(\d+)\.csv$", os.path.basename(p))
        if not m:
            raise SystemExit(f"unparsed preds file {p}")
        fam, curve, sim, rep = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        triples.setdefault((fam, curve, sim), {})[rep] = p

    SUMM = ["n_draws", "mean_delta_chi2", "mean_delta_chi2_per_dof", "rms_delta_chi2",
            "sd_delta_chi2", "max_abs_delta_chi2", "mean_delta", "sd_delta"]
    rows = []
    for (fam, curve, sim), reps in sorted(triples.items()):
        pd_nats = POST_DENOM[sim]
        per_rep = {}
        pooled_delta = []
        for rep in sorted(reps):
            d = pd.read_csv(reps[rep])
            delta = (d["pred_loglik"].to_numpy(np.float64)
                     - d["target_loglik"].to_numpy(np.float64))
            s = cell_stats(delta)
            per_rep[rep] = s
            pooled_delta.append(delta)
            rows.append(dict(family=fam, curve=curve, sim=sim, scope="per_rep", rep=rep,
                             n_dof=N_DOF, **s,
                             post_denom_nats=pd_nats,
                             sd_delta_over_post_denom=s["sd_delta"] / pd_nats))
        # rep summary: median/min/max across the 5 per-rep values, column by column
        arr = {k: np.array([per_rep[r][k] for r in sorted(per_rep)]) for k in SUMM}
        for label, fn in [("rep_median", np.median), ("rep_min", np.min), ("rep_max", np.max)]:
            agg = {k: float(fn(arr[k])) for k in SUMM}
            rows.append(dict(family=fam, curve=curve, sim=sim, scope=label, rep=label,
                             n_dof=N_DOF, **agg, post_denom_nats=pd_nats,
                             sd_delta_over_post_denom=agg["sd_delta"] / pd_nats))
        # pooled over 5 reps (5000 draws) -- mixes between-design variation
        s = cell_stats(np.concatenate(pooled_delta))
        rows.append(dict(family=fam, curve=curve, sim=sim, scope="pooled", rep="pooled",
                         n_dof=N_DOF, **s, post_denom_nats=pd_nats,
                         sd_delta_over_post_denom=s["sd_delta"] / pd_nats))

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(df)} rows)\n")
    print(f"n_data={N_DATA}  n_free={N_FREE}  n_dof={N_DOF}  "
          f"(delta_chi2 = -2*delta = 2*(target - pred); +ve => emulator LOWER likelihood)\n")

    # step 4 consistency checks
    print("=" * 72)
    print("STEP 4 CONSISTENCY CHECKS")
    kl = pd.read_csv(f"{S2}/kl_divergence.csv")
    scores = pd.concat([pd.read_csv(f) for f in glob.glob(f"{S2}/scores_*.csv")],
                       ignore_index=True)
    scores["family"] = scores["family"].str.lower()
    max_v, max_r = 0.0, 0.0
    for (fam, curve, sim), reps in sorted(triples.items()):
        pooled = np.concatenate([(pd.read_csv(reps[r])["pred_loglik"].to_numpy(np.float64)
                                   - pd.read_csv(reps[r])["target_loglik"].to_numpy(np.float64))
                                  for r in sorted(reps)])
        # (i) var(delta) == var(delta_chi2)/4  vs kl_divergence pooled_var_delta
        vdelta = float(np.var(pooled))
        vchi_over4 = float(np.var(-2.0 * pooled)) / 4.0
        k = kl[(kl.family == fam) & (kl.curve == curve) & (kl["sim"] == sim)]
        klvar = float(k["pooled_var_delta"].iloc[0]) if len(k) else np.nan
        max_v = max(max_v, abs(vdelta - klvar) / max(abs(klvar), 1e-300))
        # (ii) scores rmse_nats == sqrt(mean(delta^2)) per rep
        for r in sorted(reps):
            dl = (pd.read_csv(reps[r])["pred_loglik"].to_numpy(np.float64)
                  - pd.read_csv(reps[r])["target_loglik"].to_numpy(np.float64))
            rmse_pred = float(np.sqrt(np.mean(dl**2)))
            row = scores[(scores.family == fam) & (scores.curve == curve)
                         & (scores["sim"] == sim) & (scores.rep_offset == r)]
            if len(row):
                max_r = max(max_r, abs(rmse_pred - float(row["rmse_nats"].iloc[0]))
                            / max(abs(float(row["rmse_nats"].iloc[0])), 1e-300))
    print(f"  (i)  Var(delta) == Var(delta_chi2)/4 == kl.pooled_var_delta : "
          f"max rel discrepancy {max_v:.2e}  ({'PASS' if max_v < 1e-9 else 'FAIL'})")
    print(f"  (ii) scores.rmse_nats == sqrt(mean(delta^2)) from preds     : "
          f"max rel discrepancy {max_r:.2e}  ({'PASS' if max_r < 1e-6 else 'FAIL'})")
    print("  (iii) post_denom_nats (posterior log-lik range) + sd(delta)/post_denom per sim:")
    for sim in (74, 58, 2):
        sub = df[(df["sim"] == sim) & (df.scope == "pooled")]
        rng = sub["sd_delta_over_post_denom"].min(), sub["sd_delta_over_post_denom"].max()
        print(f"      sim{sim}: post_denom={POST_DENOM[sim]:.4f} nats  "
              f"pooled sd(delta)/post_denom in [{rng[0]:.1f}, {rng[1]:.1f}]")


if __name__ == "__main__":
    main()
