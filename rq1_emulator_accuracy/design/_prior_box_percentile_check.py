"""reproduce 02_make_training_pools.py's calibration block and report prior-percentile
facts for the design box. the calibration draws depend only on PRIORS and the seed, not
on any sim's data, so the 0.5/99.5 design box is identical for every sim (hence the object
is built with (none, none), as in _s3_ci_table). no simulator, no refit.
"""
import os, sys, json
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS

N_CALIBRATION = 10_000                                   # == 02_make_training_pools.py:84
SIMS = [2, 74, 58]
PI4_TRUTH_SIM2 = 3.764736                                # value given in the request
OUT_CSV = "results/prior_box_percentile_check.csv"
OUT_JSON = "results/prior_box_percentile_check.json"


def main():
    lp = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS)
    names = list(lp.get_param_names())
    assert len(names) == 31, names

    # verbatim reproduction of the calibration draws
    rng = np.random.default_rng(42)
    calibration_samples = []
    for _ in range(N_CALIBRATION):
        param_dict = {k: v.draw_from_prior(random_state=rng) for k, v in PRIORS.items()}
        calibration_samples.append(lp.param_value_dict_to_array(param_dict))
    calibration = np.array(calibration_samples)
    assert calibration.shape == (N_CALIBRATION, 31), calibration.shape

    p0_5 = np.percentile(calibration, 0.5, axis=0)
    p99 = np.percentile(calibration, 99.0, axis=0)
    p99_5 = np.percentile(calibration, 99.5, axis=0)

    # truth vectors, decoded exactly as hmw_5_nroy.R does
    J = json.load(open("data/sim_params.json"))
    truths = {s: np.asarray(lp.param_value_dict_to_array(J[s]), float) for s in SIMS}

    pi4 = names.index("pi[4]")

    # (a) empirical percentile of pi[4] sim2 truth under its own prior
    dec_pi4 = float(truths[2][pi4])
    def emp_pct(col, val):
        return float((calibration[:, col] < val).mean() * 100.0)
    a_pct_given = emp_pct(pi4, PI4_TRUTH_SIM2)
    a_pct_decoded = emp_pct(pi4, dec_pi4)

    # (b) 0.5th and 99.5th percentiles of pi[4] prior draws
    b_lo, b_hi = float(p0_5[pi4]), float(p99_5[pi4])

    # (c) per sim: params whose truth > 99th prior percentile
    rows, above99 = [], {}
    for s in SIMS:
        t = truths[s]
        above = [names[j] for j in range(31) if t[j] > p99[j]]
        above99[s] = above
        for j in range(31):
            rows.append(dict(sim=s, param=names[j], truth=float(t[j]),
                             prior_p0_5=float(p0_5[j]), prior_p99=float(p99[j]),
                             prior_p99_5=float(p99_5[j]),
                             truth_pct_under_prior=emp_pct(j, t[j]),
                             above_p99=bool(t[j] > p99[j])))
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    summary = dict(
        source_script="02_make_training_pools.py:83-92", rng="np.random.default_rng(42)",
        N_CALIBRATION=N_CALIBRATION, calibration_shape=list(calibration.shape),
        a_pi4_sim2=dict(value_given=PI4_TRUTH_SIM2, value_decoded=dec_pi4,
                        empirical_percentile_given=a_pct_given,
                        empirical_percentile_decoded=a_pct_decoded),
        b_pi4_prior=dict(p0_5=b_lo, p99_5=b_hi),
        c_above_p99={str(s): above99[s] for s in SIMS})
    json.dump(summary, open(OUT_JSON, "w"), indent=2)

    print(f"N_CALIBRATION={N_CALIBRATION}  calibration.shape={calibration.shape}")
    print(f"(a) pi[4] sim2 truth {PI4_TRUTH_SIM2} -> empirical percentile {a_pct_given:.4f}%  "
          f"(decoded {dec_pi4:.6f} -> {a_pct_decoded:.4f}%)")
    print(f"(b) pi[4] prior: 0.5th={b_lo:.6f}  99.5th={b_hi:.6f}")
    for s in SIMS:
        det = "; ".join(f"{p}(truth={truths[s][names.index(p)]:.4f}, p99={p99[names.index(p)]:.4f})"
                        for p in above99[s]) or "NONE"
        print(f"(c) sim{s}: params with truth > 99th prior pctile: {det}")
    print(f"wrote {OUT_CSV} and {OUT_JSON}")


if __name__ == "__main__":
    main()
