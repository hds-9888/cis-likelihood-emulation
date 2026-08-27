"""stage 3: totals in one currency (CPU-seconds) at n=10,000, using the measured single-thread
CPU fit times from stage 2. covers all five GP kernels + both ensembles. writes
stage3_cpu_currency.csv next to the speed plotdata; prints the table, panel (b) intercepts,
the projection-error verdict, the multi-threaded secondary, and the 5-kernel spreads."""
import json, os
import numpy as np, pandas as pd

OUTDIR = "results/figures/06_computational_cost/speed"
S2 = "results/reference_null_floor"
TAU_SIM = 6.844e-3
N_PRED = 4_000_000
DESIGN = 10000 * TAU_SIM
SIM_TOTAL = N_PRED * TAU_SIM                     # 27,376 s = 7.604 h
CONFIGS = ["gp_ratquad", "gp_rbf", "gp_matern52", "gp_matern32", "gp_matern12", "nn_tuned", "nn_div"]
TAU_EM = {"gp_ratquad": 2.278e-3, "gp_rbf": 2.129e-3, "gp_matern52": 2.240e-3, "gp_matern32": 2.249e-3,
          "gp_matern12": 2.198e-3, "nn_tuned": 0.378e-3, "nn_div": 0.352e-3}
WARM = {"gp_ratquad": 14.10, "gp_rbf": 13.68, "gp_matern52": 9.30, "gp_matern32": 6.47,
        "gp_matern12": 4.60, "nn_tuned": 0.0, "nn_div": 0.0}
PROJ = {"gp_ratquad": 7544, "gp_rbf": 4572, "nn_tuned": 1273, "nn_div": 219}
PILOT = {"gp_ratquad": (9.88, 45.73), "gp_rbf": (15.87, 43.35)}   # (n500, n1000) single-thread


def fit_s(m): return float(json.load(open(f"{S2}/stage2_fit_{m}_t1.json"))["wall"])
def fit_mt(m):
    d = json.load(open(f"{S2}/stage2_fit_{m}_t32.json")); return float(d["wall"]), float(d["cw"])


rows = []
for m in CONFIGS:
    p = f"{S2}/stage2_fit_{m}_t1.json"
    if not os.path.exists(p):
        print(f"  [skip] {m}: no stage2 JSON yet"); continue
    fit = fit_s(m); warm = WARM[m]; pred = N_PRED * TAU_EM[m]
    constr = DESIGN + fit + warm; total = constr + pred
    n500, n1000 = PILOT.get(m, ("", ""))
    rows.append(dict(
        config=m, design_gen_s=round(DESIGN, 2), fit_s=round(fit, 1), cache_warm_s=warm,
        predictions_4e6_s=round(pred, 1), total_s=round(total, 1), construction_s=round(constr, 1),
        construction_share=round(constr / total, 4), ratio_to_simulator_7p60h=round(total / SIM_TOTAL, 4),
        N_star=round(constr / (TAU_SIM - TAU_EM[m])), panelb_intercept_s=round(constr, 1),
        fit_s_n500=n500, fit_s_n1000=n1000, fit_s_n10000=round(fit, 1),
        proj_s=PROJ.get(m, ""), proj_err_pct=(round(100 * (fit - PROJ[m]) / PROJ[m]) if m in PROJ else "")))
df = pd.DataFrame(rows)
df.to_csv(f"{OUTDIR}/stage3_cpu_currency.csv", index=False)

print(f"Simulator baseline: 4e6 x 6.844 ms = {SIM_TOTAL:.0f} s = {SIM_TOTAL/3600:.2f} h\n")
print("=== STAGE 3 — all in CPU-seconds, n=10,000 ===")
for r in rows:
    print(f"{r['config']:12s}: design {r['design_gen_s']:.0f} + fit {r['fit_s']:.0f} + warm {r['cache_warm_s']:.0f} "
          f"+ pred {r['predictions_4e6_s']:.0f} = TOTAL {r['total_s']:.0f}s ({r['total_s']/3600:.2f}h)  "
          f"constr {100*r['construction_share']:.0f}%  ratio-to-sim {r['ratio_to_simulator_7p60h']:.3f}  N*={r['N_star']:,}")

print("\n=== panel (b) intercepts (design+fit+warm, CPU-seconds) ===")
for r in rows: print(f"  {r['config']:12s}: {r['panelb_intercept_s']:.0f}s")

print("\n=== projection error (GP ratquad/rbf, NN only) ===")
for r in rows:
    if r["proj_err_pct"] != "": print(f"  {r['config']:12s}: projected {r['proj_s']}s -> measured {r['fit_s']:.0f}s ({r['proj_err_pct']:+d}%)")

gp = [r for r in rows if r["config"].startswith("gp")]
if len(gp) == 5:
    pc = {r["config"]: TAU_EM[r["config"]] * 1000 for r in gp}
    ft = {r["config"]: r["fit_s"] for r in gp}
    pcv = np.array(list(pc.values())); ftv = np.array(list(ft.values()))
    print("\n=== 5-KERNEL SPREADS (text) ===")
    print(f"  per-call (ms): " + ", ".join(f"{k.split('_')[1]} {v:.3f}" for k, v in pc.items()))
    print(f"    range {pcv.min():.3f}-{pcv.max():.3f} ms; max/min = {pcv.max()/pcv.min():.3f} "
          f"(+{100*(pcv.max()/pcv.min()-1):.1f}%); CoV {100*pcv.std(ddof=1)/pcv.mean():.1f}%")
    print(f"  CPU fit (s):   " + ", ".join(f"{k.split('_')[1]} {v:.0f}" for k, v in ft.items()))
    print(f"    range {ftv.min():.0f}-{ftv.max():.0f} s; max/min = {ftv.max()/ftv.min():.2f}x "
          f"(+{100*(ftv.max()/ftv.min()-1):.0f}%); CoV {100*ftv.std(ddof=1)/ftv.mean():.0f}%")

print("\n=== multi-threaded secondary (NON-additive; ratquad/rbf only) ===")
for m in ["gp_ratquad", "gp_rbf"]:
    if os.path.exists(f"{S2}/stage2_fit_{m}_t32.json"):
        w, cw = fit_mt(m); print(f"  {m:12s}: {w:.0f}s wall at ~{cw:.0f} threads ({fit_s(m)/w:.1f}x over single-thread)")
print(f"\nwrote {OUTDIR}/stage3_cpu_currency.csv ({len(rows)} rows)")
