"""wave-2 design verification (deterministic CSV/array arithmetic): STEPs 3, 4, 5.16, 6.

reproduces the numbers in results/version_switch/w2_design_and_gate.md that do not need
emulator inference (that is _w2_rescore.R, step 2) or the simulator (that is
hmw_2_gen_outputs_wave2.py, step 5) or the gate (hmw_gate_targets_wave2.py, step 6-run).

step 3  truth coverage per parameter  -> results/version_switch/w2_truth_coverage_sim{S}.csv
step 4  design geometry (range fractions, NN distances, distance to wave-1 survivors)
step 5.16 per-target prevalence range wave-2 vs wave-1 -> w2_vs_w1_prevalence_range.csv
step 6  gate comparison wave-2 vs wave-1 (reinstated / newly-dropped / unchanged)

read-only except for the CSVs it writes under results/version_switch/. bounds file for the
wave-1 design box: results/version_switch/prior_box_ranges.csv (wave-1 hmer emulator ranges).
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

OUT = "results/version_switch"
HM = "results/hmer_weekly"
CANON = ([f"pi[{i}]" for i in range(6)] + ["i0", "matrix_modifiers", "psir"]
         + [f"beta[{i}]" for i in range(21)] + ["theta"])


def demangle(p):
    m = re.match(r"pi\.(\d+)\.", p); q = re.match(r"beta\.(\d+)\.", p)
    return f"pi[{m.group(1)}]" if m else (f"beta[{q.group(1)}]" if q else p)


def truth_vec(S):
    t = json.load(open("data/sim_params.json"))[S]
    return np.array(list(t["pi"]) + list(t["i0"]) + list(t["matrix_modifiers"])
                    + list(t["psir"]) + list(t["beta"]) + list(t["theta"]), float)


def load_box():
    rng = pd.read_csv(f"{OUT}/prior_box_ranges.csv")
    rng["c"] = rng["param"].map(demangle)
    lo = dict(zip(rng.c, rng.lo)); hi = dict(zip(rng.c, rng.hi))
    return np.array([lo[c] for c in CANON]), np.array([hi[c] for c in CANON])


def design(S):
    d = pd.read_csv(f"data/lhs_train_wave2_sim{S}_n10000.csv")
    d.columns = [c.replace('"', "") for c in d.columns]
    return d[CANON].to_numpy(float)


def main():
    LO, HI = load_box()
    for S in (74, 58, 2):
        X = design(S); tv = truth_vec(S)
        # step 3 truth coverage
        rows, flags = [], []
        for j, c in enumerate(CANON):
            col = X[:, j]; t = tv[j]
            q5, q95 = np.percentile(col, [5, 95]); inside = bool(col.min() <= t <= col.max())
            rows.append(dict(param=c, truth=t, design_min=col.min(), design_q05=q5,
                             design_median=np.median(col), design_q95=q95, design_max=col.max(),
                             truth_inside_range=inside, truth_quantile=float((col < t).mean())))
            if not inside:
                flags.append((c, "OUTSIDE_RANGE"))
            elif t < q5 or t > q95:
                flags.append((c, "beyond_5_95"))
        pd.DataFrame(rows).to_csv(f"{OUT}/w2_truth_coverage_sim{S}.csv", index=False)
        # step 4 geometry
        fr = (X.max(0) - X.min(0)) / (HI - LO); volfrac = float(np.prod(fr))
        Xn = (X - LO) / (HI - LO)
        nn = cKDTree(Xn).query(Xn, k=2)[0][:, 1]
        surv = pd.read_csv(f"{HM}/nroy_wave1_sim{S}_gated.csv")
        surv.columns = [demangle(c.replace('"', "")) for c in surv.columns]
        Sv = (surv[CANON].to_numpy(float) - LO) / (HI - LO)
        dsurv = cKDTree(Sv).query(Xn, k=1)[0]
        oob = int(((X < LO) | (X > HI)).any(axis=1).sum())
        print(f"sim{S}: truth flags={flags}  volfrac={volfrac:.3e}  "
              f"i0_range_frac={fr[CANON.index('i0')]:.3f}  oob_rows={oob}  "
              f"NN(min/med)={nn.min():.3f}/{np.median(nn):.3f} neardup<1e-3={int((nn<1e-3).sum())}  "
              f"d2surv(med)={np.median(dsurv):.3f}")

    # step 5.16 prevalence range comparison
    rows = []
    for S in (74, 58, 2):
        w2 = np.load(f"{HM}/wkprev_wave2_sim{S}.npy"); w1 = np.load(f"{HM}/wkprev_sim{S}.npy")
        tg = pd.read_csv(f"{HM}/targets_sim{S}.csv")
        for j, t in enumerate(tg["target"]):
            rows.append(dict(sim=S, target=t, w2_min=w2[:, j].min(), w2_max=w2[:, j].max(),
                             w1_min=w1[:, j].min(), w1_max=w1[:, j].max(),
                             w2_range_narrower=bool(np.ptp(w2[:, j]) < np.ptp(w1[:, j]))))
    pd.DataFrame(rows).to_csv(f"{OUT}/w2_vs_w1_prevalence_range.csv", index=False)

    # step 6 gate comparison
    for S in (74, 58, 2):
        w2 = pd.read_csv(f"{HM}/gate_targets_wave2_sim{S}.csv")
        w1 = pd.read_csv(f"{HM}/gate_targets_sim{S}.csv")
        a2 = dict(zip(w2.target, w2.adequate.astype(bool)))
        a1 = dict(zip(w1.target, w1.adequate.astype(bool)))
        reinstated = [t for t in w1.target if (not a1[t]) and a2[t]]
        newly = [t for t in w1.target if a1[t] and (not a2[t])]
        print(f"gate sim{S}: w2_adequate={int(w2.adequate.sum())} w1_adequate={int(w1.adequate.sum())} "
              f"reinstated={reinstated} newly_dropped={newly}")


if __name__ == "__main__":
    main()
