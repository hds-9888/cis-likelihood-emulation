"""measure the ES 3000-epoch NN build time by the same method as the figure-4.4 (panel b) build
times, for the original-vs-ES comparison.

timing scope matches _rq2_fit_cpu_stage2.py: one icelake core, single-thread; the fit loop
only (30-candidate search + 5-member final for tuned, 5-member for diversified), with design
generation, load and serialisation outside the timed region; one ensemble (sim74, n=10000),
not a mean over replicates.

it reuses that exact code (import, __main__-guarded) and changes only the epoch cap to 3000
(the models/nn_es3000 regime). writes only results/nn_es3000/timing/; resume-safe.
"""
import os, sys, json, csv

# single-thread + valid argv before importing the measurement module (its argparse
# runs at import; its main() is __main__-guarded so import does not fit anything).
sys.argv = ["_rq2_fit_cpu_es3000", "--mode", "nn_tuned", "--threads", "1", "--sim", "74"]
import _nn_ensemble_common as C
C.ES_MAX_EPOCHS = 3000                                  # the only change vs fig-4.4
import _rq2_fit_cpu_stage2 as FIT
assert FIT.C.ES_MAX_EPOCHS == 3000, "cap did not propagate"
assert FIT.ARGS.threads == 1 and FIT.SIM == 74 and not FIT.ARGS.smoke

OUT = "results/nn_es3000/timing"
DESIGN_GEN_S = 68.44                                    # shared design-gen (from _rq2_stage3)
SIM_MS = 6.17                                           # simulator per-eval (user-specified)
N_EVAL = 4_000_000
# original figure-4.4 values (stage3_cpu_currency.csv)
ORIG = {"nn_tuned": dict(construction_s=2126.5, fit_s=2058.0, pred_4e6_s=1512.0),
        "nn_div": dict(construction_s=408.5,  fit_s=340.1,  pred_4e6_s=1408.0)}


def run(mode, fn):
    out = f"{OUT}/es3000_fit_{mode}_t1.json"
    if os.path.exists(out):
        print(f"[skip] exists: {out}", flush=True); return json.load(open(out))
    print(f"=== ES3000 build timing: {mode} (1 icelake core, sim74, n10000, cap=3000) ===", flush=True)
    res = fn()                                          # the exact fig-4.4 timed fit, cap=3000
    res.update(mode=mode, threads=1, sim=74, es_max_epochs=3000,
               host=os.uname().nodename, design_gen_s=DESIGN_GEN_S,
               construction_s=float(res["wall"]) + DESIGN_GEN_S)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(out, "w"), indent=2, default=float)
    fe = [m.get("final_epoch") for m in res.get("members", [])]
    print(f"  {mode}: fit wall={res['wall']:.1f}s -> construction={res['construction_s']:.1f}s "
          f"member_final_epochs={fe}", flush=True)
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {"nn_tuned": run("nn_tuned", FIT.nn_tuned_run),
               "nn_div": run("nn_div", FIT.nn_div_run)}
    sim_total_h = SIM_MS / 1e3 * N_EVAL / 3600           # 6.856 h at 6.17 ms

    rows = []
    for mode in ("nn_tuned", "nn_div"):
        o, e = ORIG[mode], results[mode]
        pred = o["pred_4e6_s"]                           # prediction cost: original per-eval (note below)
        es_build = float(e["construction_s"])
        rows.append(dict(
            type=mode,
            orig_build_s=o["construction_s"], es_build_s=round(es_build, 1),
            build_ratio_es_over_orig=round(es_build / o["construction_s"], 3),
            pred_4e6_s=pred,
            orig_total_incl_build_h=round((o["construction_s"] + pred) / 3600, 3),
            es_total_incl_build_h=round((es_build + pred) / 3600, 3),
            sim_total_h=round(sim_total_h, 3),
            es_faster_than_sim_factor=round(sim_total_h / ((es_build + pred) / 3600), 2)))

    with open(f"{OUT}/build_time_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    L = ["# ES 3000-epoch build time vs Figure-4.4 (fixed cap 1500) build time\n",
         "Measured the SAME way: `_rq2_fit_cpu_stage2` timed fit (30-candidate search + 5-member "
         "final for tuned; 5-member for div), ONE icelake core, single-thread, sim74, n=10000, ONE "
         "ensemble; only the early-stopping cap changed 1500 -> 3000. `construction_s = design_gen "
         f"(68.44 s) + fit wall`. Simulator = {SIM_MS} ms/eval -> {sim_total_h:.3f} h at {N_EVAL:,} evals.\n",
         "Prediction cost (pred_4e6_s) is the ORIGINAL measured per-eval from stage3_cpu_currency.csv "
         "(identical architecture for div; for tuned the ES per-eval is modestly higher and is measured "
         "separately in results/nn_es3000/timing/ — build is what this job re-measures).\n",
         "| type | orig build (s) | ES build (s) | ES/orig | pred@4e6 (s) | orig total incl build (h) | "
         "ES total incl build (h) | sim total (h) | ES faster than sim (×) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['type']} | {r['orig_build_s']} | {r['es_build_s']} | {r['build_ratio_es_over_orig']} "
                 f"| {r['pred_4e6_s']} | {r['orig_total_incl_build_h']} | {r['es_total_incl_build_h']} "
                 f"| {r['sim_total_h']} | {r['es_faster_than_sim_factor']} |")
    L.append("")
    for r in rows:
        verdict = ("REMAINS faster" if r["es_faster_than_sim_factor"] > 1 else "is NO LONGER faster")
        L.append(f"- **{r['type']}**: with build included, the ES ensemble {verdict} than the simulator "
                 f"by **{r['es_faster_than_sim_factor']}×** "
                 f"({r['es_total_incl_build_h']} h vs {r['sim_total_h']} h).")
    with open(f"{OUT}/build_time_comparison.md", "w") as f:
        f.write("\n".join(L) + "\n")

    print("\n" + "\n".join(L), flush=True)
    print(f"\nwrote {OUT}/build_time_comparison.csv + .md", flush=True)


if __name__ == "__main__":
    main()
