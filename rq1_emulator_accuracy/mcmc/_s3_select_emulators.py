"""stage 1: select the six emulators for emulator-based MCMC.

selection uses posterior-region diagnostics at n=10000, recomputed directly from
results/stage2_posterior/preds/*.csv rather than verification_report.csv (which mixes preds/
and preds_gp_lc/ under duplicate n=10000 keys and cannot be filtered unambiguously). per
design, delta = pred_loglik - target_loglik:
  KL (Bevins eq.10) = 0.5*var(delta); sd_ratio = std(pred)/std(truth); gaussian_ok.

reverted designs (sd_ratio < 0.05) are excluded before ranking; then per dataset the
lowest-median-KL GP kernel and NN ensemble are taken, and within each the single lowest-KL
design. writes selection.csv (every class x dataset).
"""
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

LN2 = np.log(2.0)
PREDS = "results/stage2_posterior/preds"
OUTDIR = "results/stage3_emulator_mcmc"
os.makedirs(OUTDIR, exist_ok=True)


def count_modes(z, prominence=0.10):
    z = np.asarray(z, float)
    if z.size < 20 or not np.isfinite(z).all() or np.std(z) == 0:
        return 1
    try:
        kde = stats.gaussian_kde(z)
    except Exception:
        return 1
    grid = np.linspace(z.min(), z.max(), 512)
    dens = kde(grid)
    if dens.max() <= 0:
        return 1
    hi = dens > prominence * dens.max()
    loc = (dens[1:-1] >= dens[:-2]) & (dens[1:-1] > dens[2:]) & hi[1:-1]
    return max(1, int(loc.sum()))


def diagnostics(path):
    d = pd.read_csv(path)
    pred = d["pred_loglik"].to_numpy(np.float64)
    truth = d["target_loglik"].to_numpy(np.float64)
    delta = pred - truth
    kl_nats = 0.5 * float(np.var(delta, ddof=1))
    sd_ratio = float(np.std(pred, ddof=1) / np.std(truth, ddof=1))
    z = (delta - delta.mean()) / delta.std(ddof=1)
    skew = float(stats.skew(z)); exkurt = float(stats.kurtosis(z)); modes = count_modes(z)
    gaussian_ok = bool(abs(skew) < 0.5 and abs(exkurt) < 1.0 and modes <= 1)
    return dict(kl_nats=kl_nats, kl_bits=kl_nats / LN2, sd_ratio=sd_ratio,
                skew=skew, excess_kurtosis=exkurt, modes=modes, gaussian_ok=gaussian_ok)


def main():
    rows = []
    for p in sorted(glob.glob(f"{PREDS}/*.csv")):
        b = os.path.basename(p)
        m = re.match(r"^(gp|nn)_(.+)_sim(\d+)_rep(\d+)\.csv$", b)
        if not m:
            print(f"[skip] {b}"); continue
        fam, curve, sim, rep = m[1], m[2], int(m[3]), int(m[4])
        rows.append(dict(family=fam, curve=curve, sim=sim, n_train=10000, rep=rep,
                         **diagnostics(p)))
    df = pd.DataFrame(rows)

    # 1. exclude reverted
    n_rev = int((df.sd_ratio < 0.05).sum())
    print(f"reverted designs at n=10000 (sd_ratio < 0.05): {n_rev} excluded")
    if n_rev:
        print(df[df.sd_ratio < 0.05][["family", "curve", "sim", "rep", "sd_ratio", "kl_bits"]]
              .to_string(index=False))
    live = df[df.sd_ratio >= 0.05].copy()

    # 2 & 3. per (family, curve, sim): median/min KL, chosen (lowest-KL) design
    recs = []
    for (fam, curve, sim), g in live.groupby(["family", "curve", "sim"]):
        med = float(g.kl_bits.median()); mn = float(g.kl_bits.min())
        chosen = g.loc[g.kl_bits.idxmin()]
        recs.append(dict(family=fam, curve=curve, sim=sim, n_reps=len(g),
                         median_kl_bits=med, min_kl_bits=mn,
                         chosen_rep=int(chosen.rep),
                         chosen_kl_nats=float(chosen.kl_nats),
                         chosen_kl_bits=float(chosen.kl_bits),
                         chosen_sd_ratio=float(chosen.sd_ratio),
                         chosen_gaussian_ok=bool(chosen["gaussian_ok"]),
                         chosen_skew=float(chosen["skew"]),
                         chosen_excess_kurtosis=float(chosen["excess_kurtosis"])))
    sel = pd.DataFrame(recs)

    # winner per (family, sim) = lowest median KL class
    sel["selected"] = False
    for (fam, sim), g in sel.groupby(["family", "sim"]):
        win = g.loc[g.median_kl_bits.idxmin()]
        sel.loc[(sel.family == fam) & (sel.sim == sim) & (sel.curve == win.curve),
                "selected"] = True

    cols = ["family", "curve", "sim", "n_reps", "median_kl_bits", "min_kl_bits",
            "chosen_rep", "chosen_kl_nats", "chosen_kl_bits", "chosen_sd_ratio",
            "chosen_gaussian_ok", "chosen_skew", "chosen_excess_kurtosis", "selected"]
    sel = sel.sort_values(["sim", "family", "median_kl_bits"])[cols]
    sel.to_csv(f"{OUTDIR}/selection.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(f"\n=== selection table (results/stage3_emulator_mcmc/selection.csv) ===")
        print(sel.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    print("\n=== THE SIX SELECTED EMULATORS ===")
    six = sel[sel.selected].sort_values(["sim", "family"])
    for _, r in six.iterrows():
        flag = "" if r.chosen_gaussian_ok else "  <-- gaussian_ok = FALSE (KL not exact)"
        print(f"  sim{int(r.sim):>2} {r.family.upper():>2} {r.curve:<15} rep{int(r.chosen_rep)}: "
              f"KL = {r.chosen_kl_nats:,.1f} nats = {r.chosen_kl_bits:,.1f} bits  "
              f"sd_ratio={r.chosen_sd_ratio:.1f}  gaussian_ok={r.chosen_gaussian_ok}"
              f"  (skew={r.chosen_skew:+.2f}, exkurt={r.chosen_excess_kurtosis:+.2f}){flag}")


if __name__ == "__main__":
    main()
