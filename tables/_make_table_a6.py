"""appendix table A.6: per-parameter 95% credible intervals, tuned NN ensemble (ES-3000) vs
reference posterior, synthetic dataset 2 — longtable body only.

self-contained: computes both sides from the stored chains and reference cache (post-burn slice,
pooled over four chains). values are on the sampling (inference) scale. daggers mark parameters
whose simulator and emulator 95% intervals do not intersect. deterministic (equal-tailed
percentiles, no RNG). writes results/appendix/table_a6_ci_nn_sim2.tex (override dir with
appendix_OUT_DIR).
"""
import os, math
import numpy as np

BURN = 500_000
EMU_DIR = "results/nn_es3000/stage3_emulator_mcmc/full/nn_nn_tuned_sim2_rep4"
REF_NPZ = "results/stage3_emulator_mcmc/ref_cache/josh_ref_sim2.npz"
NAMES_NPZ = "results/stage2_posterior/test_design_sim74.npz"
OUT_DIR = os.environ.get("APPENDIX_OUT_DIR", "results/appendix")
OUT = os.path.join(OUT_DIR, "table_a6_ci_nn_sim2.tex")


def notate(p):
    if p.startswith("pi["):     return f"$\\pi_{{{p[3:-1]}}}$"
    if p == "i0":               return "$i^{+}$"
    if p == "matrix_modifiers": return "$q_{c}$"
    if p == "psir":             return "$\\psi$"
    if p == "theta":            return "$\\rho$"
    if p == "beta[0]":          return "$\\sigma_{\\epsilon}$"
    if p.startswith("beta["):   return f"$\\epsilon_{{{p[5:-1]}}}$"
    raise ValueError(p)


def sig(x, n=3):
    if x == 0 or (isinstance(x, float) and math.isnan(x)):
        return "0"
    d = n - 1 - math.floor(math.log10(abs(x)))
    d = max(d, 0)
    return f"{round(float(x), d):.{d}f}"


def main():
    NAMES = [str(n) for n in np.load(NAMES_NPZ)["names"]]
    assert len(NAMES) == 31

    # emulator: pooled post-burn ES NN chains -> 2.5/50/97.5 per param
    pool = np.concatenate([np.load(f"{EMU_DIR}/chain{c}_full.npy")[BURN:] for c in range(4)], 0).astype(np.float64)
    emu = np.percentile(pool, [2.5, 50, 97.5], axis=0)                 # (3, 31), cols in NAMES order

    # reference posterior draws (stored cache), aligned to NAMES by name
    z = np.load(REF_NPZ, allow_pickle=True)
    refnames = [str(x) for x in z["names"]]
    refX = np.asarray(z["X"], np.float64)
    ridx = [refnames.index(p) for p in NAMES]
    sim = np.percentile(refX[:, ridx], [2.5, 50, 97.5], axis=0)        # (3, 31), cols in NAMES order

    lines, nonint = [], []
    for j, p in enumerate(NAMES):
        s_lo, s_med, s_hi = sim[0, j], sim[1, j], sim[2, j]
        e_lo, e_med, e_hi = emu[0, j], emu[1, j], emu[2, j]
        intersect = not (e_hi < s_lo or s_hi < e_lo)
        if not intersect:
            nonint.append(p)
        nm = notate(p) + ("" if intersect else "$^{\\dagger}$")
        s_str = f"{sig(s_med)} ({sig(s_lo)}, {sig(s_hi)})"
        e_str = f"{sig(e_med)} ({sig(e_lo)}, {sig(e_hi)})"
        lines.append(f"{nm} & {s_str} & {e_str} \\\\")

    os.makedirs(OUT_DIR, exist_ok=True)
    open(OUT, "w").write("\n".join(lines) + "\n")

    print(f"wrote {OUT}  ({len(lines)} rows)")
    print(f"non-intersecting intervals (daggered): {nonint}  count={len(nonint)}  "
          f"(expect exactly 3: i0, psir, beta[0])")


if __name__ == "__main__":
    main()
