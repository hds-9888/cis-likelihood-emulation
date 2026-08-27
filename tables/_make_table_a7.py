"""appendix table A.7: per-parameter NROY intervals, all three datasets — longtable body only. 31
rows x 6 columns: for datasets 74, 58, 2, the retained width as a fraction of the wave-1 range and
as a multiple of the 95% posterior credible interval.

self-contained. the retained region is the best-available NROY — the two-wave intersection for
sims 74 and 58, the single wave for sim 2 (which has no wave 2) — but the fraction denominator is
always the wave-1 design range. deterministic (equal-tailed percentiles, no RNG); read-only, no
simulator. writes results/appendix/table_a7_nroy_marginals.tex (override dir with appendix_OUT_DIR).
"""
import os, re
import numpy as np, pandas as pd

HM = "results/hmer_weekly"
REFCACHE = "results/stage3_emulator_mcmc/ref_cache"
NAMES_NPZ = "results/stage2_posterior/test_design_sim74.npz"
OUT_DIR = os.environ.get("APPENDIX_OUT_DIR", "results/appendix")
OUT = os.path.join(OUT_DIR, "table_a7_nroy_marginals.tex")

DATASETS = [74, 58, 2]
FINAL_WAVE = {74: 2, 58: 2, 2: 1}        # best-available NROY: two-wave for 74/58, one-wave for 2


def notate(p):
    if p.startswith("pi["):     return f"$\\pi_{{{p[3:-1]}}}$"
    if p == "i0":               return "$i^{+}$"
    if p == "matrix_modifiers": return "$q_{c}$"
    if p == "psir":             return "$\\psi$"
    if p == "theta":            return "$\\rho$"
    if p == "beta[0]":          return "$\\sigma_{\\epsilon}$"
    if p.startswith("beta["):   return f"$\\epsilon_{{{p[5:-1]}}}$"
    raise ValueError(p)


def norm(c):                              # R-mangled "pi.0." -> "pi[0]"
    m = re.match(r'^([A-Za-z_]+)\.(\d+)\.$', c)
    return f"{m.group(1)}[{m.group(2)}]" if m else c


def read_params(path):
    df = pd.read_csv(path)
    df.columns = [norm(c) for c in df.columns]
    return df


def main():
    NAMES = [str(n) for n in np.load(NAMES_NPZ)["names"]]
    assert len(NAMES) == 31

    # per dataset: frac (nroy width / wave-1 bound width) and ratio (nroy width / ref 95% CrI width)
    frac = {ds: {} for ds in DATASETS}
    ratio = {ds: {} for ds in DATASETS}
    for ds in DATASETS:
        w = FINAL_WAVE[ds]
        nroy = read_params(f"{HM}/nroy_wave{w}_sim{ds}_gated.csv")
        wk = read_params(f"{HM}/wkprev_sim{ds}_params.csv")
        lo, hi = wk.min(axis=0), wk.max(axis=0)
        z = np.load(f"{REFCACHE}/josh_ref_sim{ds}.npz", allow_pickle=True)
        refnames = [str(x) for x in z["names"]]
        refX = np.asarray(z["X"], np.float64)
        assert list(nroy.columns) == refnames == list(lo.index), f"sim{ds}: column/name order mismatch"
        for p in NAMES:
            v = nroy[p].to_numpy()
            n_p2, n_p97 = np.percentile(v, [2.5, 97.5])
            n_w = float(n_p97 - n_p2)
            b_w = float(hi[p] - lo[p])
            r_p2, r_p97 = np.percentile(refX[:, refnames.index(p)], [2.5, 97.5])
            r_w = float(r_p97 - r_p2)
            frac[ds][p] = n_w / b_w if b_w else float("nan")
            ratio[ds][p] = n_w / r_w if r_w else float("nan")

    lines = []
    for p in NAMES:
        cells = []
        for ds in DATASETS:
            cells.append(f"{frac[ds][p]:.3f}")
            cells.append(f"{ratio[ds][p]:.2f}")
        lines.append(f"{notate(p)} & " + " & ".join(cells) + " \\\\")

    os.makedirs(OUT_DIR, exist_ok=True)
    open(OUT, "w").write("\n".join(lines) + "\n")

    print(f"wrote {OUT}  ({len(lines)} rows)  FINAL_WAVE={FINAL_WAVE}")
    print("column summaries (Table 4.3 check): median [min, max]")
    for ds in DATASETS:
        f = np.array([frac[ds][p] for p in NAMES]); r = np.array([ratio[ds][p] for p in NAMES])
        print(f"  dataset {ds}: frac  {np.median(f):.3f} [{f.min():.3f}, {f.max():.3f}]"
              f"   ratio  {np.median(r):.2f} [{r.min():.2f}, {r.max():.2f}]")


if __name__ == "__main__":
    main()
