"""day-0 prevalence ratio (stored / re-simulated) across the 100 sims, one row per sim.

ratio definition:
    ratio = median over the 6 age strata of ( stored_prevalence[day0] / resim_prevalence[day0] )
i.e. the median of the per-stratum ratios, not the ratio of medians. the stored_prev_day0 /
resim_prev_day0 columns are the median-over-strata day-0 prevalence (context only; they need
not divide exactly to `ratio`).

the re-simulation uses whichever covid19_seir is first on sys.path (set via --cis-root), so the
same script produces both the current-state (bc75907) and fork-state (dfcfd80) tables — the only
difference is the covid19_seir checkout. runs the simulator only (no MCMC).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cis-root", required=True, help="path to a CIS-seir dir (sim_study + covid19_seir)")
    ap.add_argument("--data-root", required=True, help="absolute path to data/ (sim_output.csv, sim_params.json)")
    ap.add_argument("--out", required=True, help="absolute output CSV path")
    ap.add_argument("--label", default="", help="tag for the log line")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.cis_root, "sim_study_EoE_fixed"))
    sys.path.insert(0, args.cis_root)
    import warnings
    warnings.filterwarnings("ignore")
    from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS

    import covid19_seir.models.prevalence_model as pm
    try:
        head = subprocess.check_output(
            ["git", "-C", os.path.join(args.cis_root, "covid19_seir"), "rev-parse", "HEAD"],
            text=True).strip()
    except Exception:
        head = "unknown"
    print(f"[{args.label}] covid19_seir from {pm.__file__}")
    print(f"[{args.label}] covid19_seir HEAD = {head}")

    CANON = ([f"pi[{i}]" for i in range(6)] + ["i0", "matrix_modifiers", "psir"]
             + [f"beta[{i}]" for i in range(21)] + ["theta"])
    lp = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS)
    sp = json.load(open(os.path.join(args.data_root, "sim_params.json")))
    d = pd.read_csv(os.path.join(args.data_root, "sim_output.csv"),
                    dtype={"age": "string"}, parse_dates=["date"], index_col=0)

    rows = []
    for S in range(100):
        ds = d[d["sim"] == S]
        if len(ds) != 882:
            continue
        stored_p = ds["prevalence"].to_numpy().reshape(147, 6)          # (day, stratum)
        a = np.asarray(lp.param_value_dict_to_array(sp[S]), float)
        res = lp.simulate(parameters=a, return_theta=True)[0]
        re_p = np.asarray(res[1])                                        # prevalence, (day, stratum)
        ratio = float(np.median(stored_p[0] / np.maximum(re_p[0], 1e-12)))   # median of per-stratum ratios
        rows.append(dict(sim_id=S,
                         stored_prev_day0=float(np.median(stored_p[0])),
                         resim_prev_day0=float(np.median(re_p[0])),
                         ratio=ratio,
                         psir=float(a[CANON.index("psir")]),
                         i0=float(a[CANON.index("i0")])))
    df = pd.DataFrame(rows, columns=["sim_id", "stored_prev_day0", "resim_prev_day0",
                                     "ratio", "psir", "i0"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    r = df["ratio"].to_numpy()
    print(f"[{args.label}] n={len(df)}  ratio median={np.median(r):.4f} "
          f"min={r.min():.4f} max={r.max():.4f}  -> wrote {args.out}")


if __name__ == "__main__":
    main()
