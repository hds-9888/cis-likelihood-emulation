"""Bevins, Gessey-Jones & Handley (2025) eq. (10) KL divergence from stage-2 preds.

delta log L = emulator - simulator log-likelihood (pred_loglik - target_loglik), over the
posterior test draws. for each (family, curve, sim): pooled over the 5 reps (5000 draws;
mixes rep-to-rep emulator variability) and per-rep (1000 draws each), summarised.

  D_KL_expansion = 0.5 * var_P[delta]                      (lowest-order / half-variance)
  D_KL_exact (Bevins et al. 2025 eq 6, assumption-free):
      D_KL = logsumexp(delta) - log(N) - mean(delta)       (nats)
      [the self-normalised ehat - logZ collapses to log N when ESS -> 1]
      ESS  = exp(2*lse - logsumexp(2*delta))   [count];  report ESS/N as a diagnostic only

reports numbers only; no clipping, no dropping; stops on any non-finite delta.
writes results/stage2_posterior/kl_divergence.csv (one row per family,curve,sim).
"""
import glob
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp

PREDS = "results/stage2_posterior/preds"
OUT = "results/stage2_posterior/kl_divergence.csv"
LN2 = np.log(2.0)
POST_DENOM = {74: 30.810433891343564, 58: 39.94052779800268, 2: 16.40078464997248}


def submodule_head():
    try:
        return subprocess.check_output(
            ["git", "-C", "CIS-seir/covid19_seir", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "UNKNOWN"


def kl_from_delta(delta):
    """all quantities for one delta vector (Bevins convention: emulator - simulator)."""
    n = len(delta)
    var = float(np.var(delta))                       # population variance
    dkl_exp = 0.5 * var
    # Bevins et al. (2025) eq (6), assumption-free, log-space. the previous self-normalised
    # form (ehat - logZ, ehat = sum(softmax(delta)*delta)) collapses to log N when the
    # importance weights collapse (ESS->1) and so read a spurious ln(N) for every degenerate
    # cell; replaced with the direct estimator that does not require the weights to be usable.
    lse = logsumexp(delta)
    dkl_exact = float(lse - np.log(n) - np.mean(delta))   # eq (6): logsumexp(d) - log N - mean(d)
    ess = float(np.exp(2 * lse - logsumexp(2 * delta)))   # ESS of exp(delta) weights (diagnostic only)
    return dict(n=n, mean_delta=float(np.mean(delta)), sd_delta=float(np.std(delta)),
                var_delta=var, max_abs_delta=float(np.max(np.abs(delta))),
                dkl_expansion_nats=dkl_exp, dkl_expansion_bits=dkl_exp / LN2,
                dkl_exact_nats=float(dkl_exact), dkl_exact_bits=float(dkl_exact) / LN2,
                ess=ess, ess_frac=ess / n)


def main():
    HEAD = submodule_head()
    # discover (family, curve, sim) triples from the preds filenames
    triples = {}
    for p in sorted(glob.glob(f"{PREDS}/*.csv")):
        b = os.path.basename(p)
        m = re.match(r"^(gp|nn)_(.+)_sim(\d+)_rep(\d+)\.csv$", b)
        if not m:
            print(f"  [skip] unparsed preds file {b}")
            continue
        fam, curve, sim, rep = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        triples.setdefault((fam, curve, sim), {})[rep] = p

    n_nonfinite_total = 0
    rows = []
    for (fam, curve, sim), reps in sorted(triples.items()):
        per_rep, pooled = [], []
        for rep in sorted(reps):
            d = pd.read_csv(reps[rep])
            delta = (d["pred_loglik"].to_numpy(np.float64)
                     - d["target_loglik"].to_numpy(np.float64))   # emulator - simulator
            nf = int((~np.isfinite(delta)).sum())
            if nf:
                n_nonfinite_total += nf
                print(f"  NON-FINITE: {fam} {curve} sim{sim} rep{rep}: {nf} of {len(delta)}")
                continue
            per_rep.append((rep, kl_from_delta(delta)))
            pooled.append(delta)
        if n_nonfinite_total:
            continue
        pooled = np.concatenate(pooled)
        P = kl_from_delta(pooled)                     # pooled over 5 reps
        # per-rep summary
        rr = np.array([r[1]["dkl_expansion_nats"] for r in per_rep])
        ess_rr = np.array([r[1]["ess_frac"] for r in per_rep])
        row = dict(family=fam, curve=curve, sim=sim, n_reps=len(per_rep),
                   sign_convention="delta = emulator - simulator (pred - target)",
                   post_denom_nats=POST_DENOM[sim],
                   # pooled (5000 draws)
                   pooled_n=P["n"], pooled_mean_delta=P["mean_delta"],
                   pooled_sd_delta=P["sd_delta"], pooled_var_delta=P["var_delta"],
                   pooled_max_abs_delta=P["max_abs_delta"],
                   pooled_dkl_expansion_nats=P["dkl_expansion_nats"],
                   pooled_dkl_expansion_bits=P["dkl_expansion_bits"],
                   pooled_dkl_exact_nats=P["dkl_exact_nats"],
                   pooled_dkl_exact_bits=P["dkl_exact_bits"],
                   pooled_ess_frac=P["ess_frac"],
                   # per-REP summary (each rep 1000 draws)
                   perrep_dkl_expansion_nats_median=float(np.median(rr)),
                   perrep_dkl_expansion_nats_min=float(rr.min()),
                   perrep_dkl_expansion_nats_max=float(rr.max()),
                   perrep_ess_frac_median=float(np.median(ess_rr)),
                   perrep_ess_frac_min=float(ess_rr.min()),
                   perrep_ess_frac_max=float(ess_rr.max()),
                   submodule_commit=HEAD, note="switched-simulator figures")
        rows.append(row)
        flag = " <ESS/N<0.01>" if P["ess_frac"] < 0.01 else ""
        print(f"  {fam:>2} {curve:<15} sim{sim}: pooled Var={P['var_delta']:.1f}  "
              f"D_KL_exp={P['dkl_expansion_nats']:.1f} nats ({P['dkl_expansion_bits']:.1f} bits)  "
              f"D_KL_exact={P['dkl_exact_nats']:.1f} nats  ESS/N={P['ess_frac']:.2e}  "
              f"max|delta|={P['max_abs_delta']:.0f}{flag}")

    if n_nonfinite_total:
        sys.exit(f"FATAL: {n_nonfinite_total} non-finite delta values found; "
                 f"refusing to filter or write. Investigate the preds files.")

    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}  ({len(rows)} rows)  submodule={HEAD[:12]}")


if __name__ == "__main__":
    main()
