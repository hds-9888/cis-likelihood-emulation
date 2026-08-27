"""regenerate fig_computational_cost (RQ2 cost breakdown) with the NN values from
the ES 3000-epoch build + per-evaluation timing (results/nn_es3000/timing/),
replacing the fixed-epoch NN values. GP and simulator rows are read unchanged from
the original stage3_cpu_currency.csv, so those bars are identical to the original.
same layout/dimensions/fonts as _rq2_cost_breakdown_fig.py. writes only to
results/nn_es3000/figures/. read-only w.r.t. inputs.

NN replacements (one icelake core, single-thread, sim74, n=10000; measured the same
way as the original):
  * construction_s : results/nn_es3000/timing/es3000_fit_{nn_tuned,nn_div}_t1.json
  * per-eval (ms)  : results/nn_es3000/timing/nn_es_vs_orig_summary.csv  es_median_ms_mean
  * total_s        : ES construction_s + (ES per-eval / 1000 * 4e6)
"""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORIG = "results/figures/06_computational_cost/speed"
TIM = "results/nn_es3000/timing"
OUT = "results/nn_es3000/figures"; os.makedirs(OUT, exist_ok=True)
CM = 1 / 2.54
C_SIM, C_GP, C_NN = "#666666", "#0072B2", "#E69F00"
N_EVAL = 4_000_000

S3 = pd.read_csv(f"{ORIG}/stage3_cpu_currency.csv").set_index("config")
TAU_SIM_MS = float(S3.iloc[0]["design_gen_s"]) / 10000 * 1000          # 6.844 ms (unchanged)
SIM_TOTAL_H = N_EVAL * TAU_SIM_MS / 1000 / 3600                        # 7.604 h (unchanged)

# ES NN replacements
summ = pd.read_csv(f"{TIM}/nn_es_vs_orig_summary.csv").set_index("tag")
ES = {}
for mode, tag in (("nn_tuned", "tuned"), ("nn_div", "div")):
    constr = float(json.load(open(f"{TIM}/es3000_fit_{mode}_t1.json"))["construction_s"])
    per_eval_ms = float(summ.loc[tag, "es_median_ms_mean"])
    pred_s = per_eval_ms / 1000.0 * N_EVAL
    ES[mode] = dict(per_eval_ms=per_eval_ms, construction_s=constr,
                    pred_s=pred_s, total_s=constr + pred_s)

LAB = {"gp_ratquad": "GP rational\nquadratic", "gp_rbf": "GP squared\nexponential",
       "gp_matern52": "GP Matérn-5/2", "gp_matern32": "GP Matérn-3/2", "gp_matern12": "GP Matérn-1/2",
       "nn_tuned": "NN tuned", "nn_div": "NN diversified"}
ORDER = ["gp_ratquad", "gp_rbf", "gp_matern52", "gp_matern32", "gp_matern12", "nn_tuned", "nn_div"]

M = [dict(label="simulator", color=C_SIM, mk="o", per_eval=TAU_SIM_MS, constr_s=None,
          pred_h=SIM_TOTAL_H, total_h=SIM_TOTAL_H)]
compare = []
for cfg in ORDER:
    r = S3.loc[cfg]
    old_pe = float(r["predictions_4e6_s"]) / N_EVAL * 1000
    old_constr = float(r["construction_s"]); old_total_h = float(r["total_s"]) / 3600
    if cfg in ES:                                            # ES override for NN
        pe = ES[cfg]["per_eval_ms"]; constr = ES[cfg]["construction_s"]
        pred_h = ES[cfg]["pred_s"] / 3600; total_h = ES[cfg]["total_s"] / 3600
    else:                                                    # GP unchanged
        pe = old_pe; constr = old_constr; pred_h = float(r["predictions_4e6_s"]) / 3600; total_h = old_total_h
    M.append(dict(label=LAB[cfg], color=(C_NN if cfg.startswith("nn") else C_GP),
                  mk=("^" if cfg.startswith("nn") else "o"),
                  per_eval=pe, constr_s=constr, pred_h=pred_h, total_h=total_h))
    compare.append(dict(method=LAB[cfg].replace("\n", " "),
                        old_per_eval_ms=round(old_pe, 3), new_per_eval_ms=round(pe, 3),
                        old_construction_s=round(old_constr, 1), new_construction_s=round(constr, 1),
                        old_total_h=round(old_total_h, 3), new_total_h=round(total_h, 3),
                        changed=(cfg in ES)))
x = np.arange(len(M)); SZ = 26

fig, (aA, aB, aC) = plt.subplots(3, 1, figsize=(18 * CM, 20 * CM), sharex=True, constrained_layout=True)
for m, xi in zip(M, x):
    aA.scatter(xi, m["per_eval"], marker="o", s=SZ, color="black", zorder=3)
aA.set_ylim(0, TAU_SIM_MS * 1.08); aA.set_ylabel("cost per evaluation (ms)")
aA.set_title("(a) Time for a single likelihood evaluation", fontsize=9)

cmax = max(m["constr_s"] for m in M if m["constr_s"] is not None)
for m, xi in zip(M, x):
    if m["constr_s"] is not None:
        aB.scatter(xi, m["constr_s"], marker="o", s=SZ, color="black", zorder=3)
aB.set_ylim(0, cmax * 1.08); aB.set_ylabel("construction cost (s)")
aB.set_title("(b) Time to build the emulator", fontsize=9)

for m, xi in zip(M, x):
    aC.scatter(xi, m["total_h"], marker="o", s=SZ, color="black", zorder=3)
aC.set_ylim(0, SIM_TOTAL_H * 1.08); aC.set_ylabel("total cost of one run (h)")
aC.set_title("(c) Total time to build the emulator and perform\n4,000,000 likelihood evaluations", fontsize=9)

for a in (aA, aB, aC):
    a.grid(axis="y", color="0.85", lw=0.6); a.set_axisbelow(True)
    a.tick_params(axis="x", length=0)
aC.set_xticks(x); aC.set_xticklabels([m["label"] for m in M], fontsize=7.5)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_computational_cost.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
plt.close(fig)

pd.DataFrame([dict(method=m["label"].replace("\n", " "), per_eval_ms=m["per_eval"],
                   construction_s=(np.nan if m["constr_s"] is None else m["constr_s"]),
                   prediction_only_h=m["pred_h"], total_h=m["total_h"]) for m in M]
             ).to_csv(f"{OUT}/fig_computational_cost_plotdata.csv", index=False)
cmp = pd.DataFrame(compare)
cmp.to_csv(f"{OUT}/fig_computational_cost_old_vs_new.csv", index=False)
print(f"tau_sim={TAU_SIM_MS:.3f} ms (unchanged)  sim total={SIM_TOTAL_H:.3f} h (unchanged)")
print(cmp.to_string(index=False))
print(f"\nwrote {OUT}/fig_computational_cost.pdf + .png + _plotdata.csv + _old_vs_new.csv")
