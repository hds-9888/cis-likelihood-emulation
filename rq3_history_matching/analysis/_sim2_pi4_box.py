"""task D: how unusual is sim2's pi[4] box violation? replicates 02_make_training_pools.py's
box construction exactly (default_rng(42), 10,000 prior draws, [0.5,99.5] percentile — the
box is sim-independent, drawn from shared PRIORS) and reports, per sim, which of the 31 truth
components fall outside the box and by what relative margin, plus each truth component's
percentile position within the 10,000 calibration draws. read-only. light (prior draws only,
no simulator)."""
import json
import sys

import numpy as np

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS, N_DAYS, N_STRATA
import pandas as pd

CANON = ([f"pi[{i}]" for i in range(6)] + ["i0", "matrix_modifiers", "psir"]
         + [f"beta[{i}]" for i in range(21)] + ["theta"])

# one log_posterior (any sim; param_value_dict_to_array is data-independent) — match 02 exactly
d = pd.read_csv("data/sim_output.csv", dtype={"age": "string"}, parse_dates=["date"], index_col=0)
ds = d[d["sim"] == 2]
lp = PROBABILISTIC_MODEL_CLASS(model, ds["obs_positives"].to_numpy().reshape((N_DAYS, N_STRATA)),
                               ds["num_tests"].to_numpy().reshape((N_DAYS, N_STRATA)), PRIORS)
pnames = lp.get_param_names()
assert pnames == CANON, f"param order != canonical: {pnames[:8]}"

# replicate 02_make_training_pools.py lines 83-93 exactly
rng = np.random.default_rng(42)
N_CALIBRATION = 10_000
cal = np.array([lp.param_value_dict_to_array(
    {k: v.draw_from_prior(random_state=rng) for k, v in PRIORS.items()})
    for _ in range(N_CALIBRATION)])
lower = np.percentile(cal, 0.5, axis=0)
upper = np.percentile(cal, 99.5, axis=0)
print(f"calibration {cal.shape}; box is sim-independent.")
print(f"box pi[4] = [{lower[CANON.index('pi[4]')]:.5f}, {upper[CANON.index('pi[4]')]:.5f}]  "
      f"(task states max 3.7393)")

truth_all = json.load(open("data/sim_params.json"))
def truth_vec(S):
    t = truth_all[S]
    return np.array(list(t['pi']) + list(t['i0']) + list(t['matrix_modifiers'])
                    + list(t['psir']) + list(t['beta']) + list(t['theta']), float)

width = upper - lower
for S in (74, 58, 2):
    tv = truth_vec(S)
    below = tv < lower; above = tv > upper; outside = below | above
    # percentile position of each truth component within the calibration draws
    pct = np.array([(cal[:, j] < tv[j]).mean() * 100 for j in range(31)])
    rows = []
    for j, c in enumerate(CANON):
        margin = 0.0
        if outside[j]:
            margin = ((tv[j] - upper[j]) if above[j] else (lower[j] - tv[j])) / width[j]
        rows.append(dict(sim=S, param=c, truth=tv[j], box_lo=lower[j], box_hi=upper[j],
                         outside=bool(outside[j]), rel_margin_outside=margin, truth_pctile=pct[j]))
    df = pd.DataFrame(rows)
    df.to_csv(f"results/version_switch/sim2_pi4_box_sim{S}.csv", index=False)
    n_out = int(outside.sum())
    print(f"\nsim{S}: {n_out}/31 truth components OUTSIDE the box")
    for _, r in df[df.outside].iterrows():
        print(f"    {r['param']:16s} truth={r['truth']:.4f} box=[{r['box_lo']:.4f},{r['box_hi']:.4f}] "
              f"rel_margin={r['rel_margin_outside']*100:.2f}% pctile={r['truth_pctile']:.2f}")
    # extreme-but-inside (tail) components for context
    tail = df[(~df.outside) & ((df.truth_pctile < 2.5) | (df.truth_pctile > 97.5))]
    if len(tail):
        print(f"   inside-but-tail (pctile <2.5 or >97.5): "
              + ", ".join(f"{r['param']}({r['truth_pctile']:.1f})" for _, r in tail.iterrows()))
print("\nwrote results/version_switch/sim2_pi4_box_sim{74,58,2}.csv")
