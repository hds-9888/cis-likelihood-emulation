"""full-precision per-parameter convergence diagnostics for the six emulator-MCMC runs.

rank-normalised split R-hat (az.rhat method="rank"), bulk ESS, tail ESS for each of
the 31 inferred parameters, from the post-burn-in slice [500000:] of the four stored
chains per run. no rounding. writes results/appendix/table_a51_convergence.csv
(186 rows: family, sim, param, r_hat, ess_bulk, ess_tail).

NN chains are read from results/nn_es3000/stage3_emulator_mcmc/full (the ES-3000 runs),
not results/stage3_emulator_mcmc/full (those are the superseded 300-epoch chains).

optional argv filter (smoke): pass one or more keys from {GP74,GP58,GP2,NN74,NN58,NN2}
to compute only those and print (no CSV written unless all six run).
"""
import os, sys, time
import numpy as np, pandas as pd, arviz as az

GP_FULL = "results/stage3_emulator_mcmc/full"
NN_FULL = "results/nn_es3000/stage3_emulator_mcmc/full"          # ES-3000 NN chains
BURN = 500_000
OUT = "results/appendix/table_a51_convergence.csv"
NAMES = [str(n) for n in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]
assert len(NAMES) == 31, len(NAMES)

RUNS = [  # key, family, sim, rep, full_dir
    ("GP74", "GP", 74, 2, GP_FULL), ("GP58", "GP", 58, 5, GP_FULL), ("GP2", "GP", 2, 5, GP_FULL),
    ("NN74", "NN", 74, 2, NN_FULL), ("NN58", "NN", 58, 3, NN_FULL), ("NN2", "NN", 2, 4, NN_FULL),
]


def diagnostics(fam, sim, rep, full):
    tag = ("gp_ratquad" if fam == "GP" else "nn_nn_tuned") + f"_sim{sim}_rep{rep}"
    arr = np.stack([np.load(f"{full}/{tag}/chain{ci}_full.npy")[BURN:].astype(np.float64)
                    for ci in range(4)], 0)                       # (4, 500000, 31)
    idata = az.from_dict(posterior={NAMES[p]: arr[:, :, p] for p in range(31)})
    rh = az.rhat(idata, method="rank")
    eb = az.ess(idata, method="bulk")
    et = az.ess(idata, method="tail")
    return (np.array([float(rh[n]) for n in NAMES]),
            np.array([float(eb[n]) for n in NAMES]),
            np.array([float(et[n]) for n in NAMES]))


def main():
    sel = [a for a in sys.argv[1:]]
    runs = [r for r in RUNS if not sel or r[0] in sel]
    write = (len(runs) == len(RUNS))
    rows, summary = [], []
    for key, fam, sim, rep, full in runs:
        t0 = time.time()
        rhat, essb, esst = diagnostics(fam, sim, rep, full)
        for p in range(31):
            rows.append(dict(family=fam, sim=sim, param=NAMES[p],
                             r_hat=rhat[p], ess_bulk=essb[p], ess_tail=esst[p]))
        n_below = int((rhat < 1.01).sum())
        summary.append((key, fam, sim, rhat.max(), essb.min(), esst.min(), n_below))
        print(f"[{key}] {time.time()-t0:.0f}s  max_rhat={rhat.max():.6f}  min_ess_bulk={essb.min():.1f}  "
              f"min_ess_tail={esst.min():.1f}  n(rhat<1.01)={n_below}/31", flush=True)

    df = pd.DataFrame(rows, columns=["family", "sim", "param", "r_hat", "ess_bulk", "ess_tail"])
    if write:
        os.makedirs("results/appendix", exist_ok=True)
        df.to_csv(OUT, index=False)                               # full float precision, no rounding
        print(f"\nwrote {OUT}  ({len(df)} rows)")
    else:
        print(f"\n(subset {sel}: {len(df)} rows computed, CSV not written)")

    print("\n===== per-run summary =====")
    print(f"{'run':5} {'max_rhat(4dp)':>14} {'min_ess_bulk':>13} {'min_ess_tail':>13} {'n(rhat<1.01)':>13}")
    for key, fam, sim, mx, mb, mt, nb in summary:
        print(f"{key:5} {mx:14.4f} {mb:13.1f} {mt:13.1f} {nb:13d}")


if __name__ == "__main__":
    main()
