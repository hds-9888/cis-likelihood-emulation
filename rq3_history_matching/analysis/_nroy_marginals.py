"""marginal NROY ranges vs reference-posterior ranges, per parameter per HM config.

for each of the five history-matching configurations (sim74 w1/w2, sim58 w1/w2,
sim2 w1), the NROY subset is the set of grid points with max implausibility <= 3 --
which is exactly what results/hmer_weekly/nroy_wave{W}_sim{S}_gated.csv stores (the
gated sweep over the same 50,000-point grid that produced the table-4.4 NROY %).

wave-1 design bounds = the emulators' ranges = per-parameter min/max of the wave-1
training pool (wkprev_sim{S}_params.csv, 10,000 rows) -- hmw_5_nroy.R:24-26,178-194.
the denominator is always the wave-1 bounds, for wave-2 configs too.

reference posterior = Josh/Blake draws, raw sampling scale, canonical order (matches
the HM columns exactly), from the cached results/stage3_emulator_mcmc/ref_cache/
josh_ref_sim{S}.npz. read-only; no simulator, no refit.
"""
import re
import numpy as np, pandas as pd

HM = "results/hmer_weekly"
REFCACHE = "results/stage3_emulator_mcmc/ref_cache"
OUT = "results/nroy_marginals.csv"
CONFIGS = [("sim74_wave1", 74, 1, f"{HM}/nroy_wave1_sim74_gated.csv"),
           ("sim74_wave2", 74, 2, f"{HM}/nroy_wave2_sim74_gated.csv"),
           ("sim58_wave1", 58, 1, f"{HM}/nroy_wave1_sim58_gated.csv"),
           ("sim58_wave2", 58, 2, f"{HM}/nroy_wave2_sim58_gated.csv"),
           ("sim2_wave1", 2, 1, f"{HM}/nroy_wave1_sim2_gated.csv")]


def norm(c):
    m = re.match(r'^([A-Za-z_]+)\.(\d+)\.$', c)          # R-mangled "pi.0." -> "pi[0]"
    return f"{m.group(1)}[{m.group(2)}]" if m else c


def read_params(path):
    df = pd.read_csv(path)
    df.columns = [norm(c) for c in df.columns]
    return df


def bounds_for(sim):
    wk = read_params(f"{HM}/wkprev_sim{sim}_params.csv")
    return wk.min(axis=0), wk.max(axis=0)                # lo, hi per param (series)


def ref_for(sim):
    z = np.load(f"{REFCACHE}/josh_ref_sim{sim}.npz", allow_pickle=True)
    return [str(x) for x in z["names"]], np.asarray(z["X"], float)


def main():
    rows = []
    ref_cache = {}
    for cfg, sim, wave, path in CONFIGS:
        nroy = read_params(path)
        lo, hi = bounds_for(sim)
        if sim not in ref_cache:
            ref_cache[sim] = ref_for(sim)
        refnames, refX = ref_cache[sim]
        assert list(nroy.columns) == refnames, f"{cfg}: column/name order mismatch"
        assert list(lo.index) == refnames, f"{cfg}: bounds order mismatch"
        for j, p in enumerate(refnames):
            v = nroy[p].to_numpy()
            n_lo, n_hi = float(v.min()), float(v.max())
            n_p2, n_p97 = np.percentile(v, [2.5, 97.5])
            n_w = float(n_p97 - n_p2)
            b_lo, b_hi = float(lo[p]), float(hi[p]); b_w = b_hi - b_lo
            r_p2, r_p97 = np.percentile(refX[:, j], [2.5, 97.5])
            r_w = float(r_p97 - r_p2)
            rows.append(dict(
                config=cfg, sim=sim, wave=wave, param=p, n_nroy=len(v),
                nroy_min=n_lo, nroy_max=n_hi, nroy_p2_5=float(n_p2), nroy_p97_5=float(n_p97),
                nroy_width=n_w, bound_lo=b_lo, bound_hi=b_hi, bound_width=b_w,
                nroy_width_frac_bounds=(n_w / b_w if b_w else np.nan),
                ref_p2_5=float(r_p2), ref_p97_5=float(r_p97), ref_width=r_w,
                ref_width_frac_bounds=(r_w / b_w if b_w else np.nan),
                ratio_nroy_to_ref=(n_w / r_w if r_w else np.nan)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT}  ({len(df)} rows = {df.param.nunique()} params x {df.config.nunique()} configs)")

    r = df.dropna(subset=["ratio_nroy_to_ref"]).sort_values("ratio_nroy_to_ref")
    cols = ["config", "param", "nroy_width", "ref_width", "ratio_nroy_to_ref",
            "nroy_width_frac_bounds", "ref_width_frac_bounds"]
    pd.set_option("display.width", 200)
    print("\n===== 10 LARGEST NROY-to-posterior width ratio (least narrowed relative to posterior) =====")
    print(r.tail(10).iloc[::-1][cols].to_string(index=False))
    print("\n===== 10 SMALLEST NROY-to-posterior width ratio (closest to posterior) =====")
    print(r.head(10)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
