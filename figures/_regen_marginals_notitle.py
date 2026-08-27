"""regenerate the six per-run marginal-posterior figures (fig_diag_marginal_*)
titleless, after removing the suptitle from _s3_diag's marginal panel. runs the
exact _s3_diag.main for each SPEC, pointing FULL/OUTDIR at the ES 3000-epoch dir
for the NN runs and the default dir for the GP runs. read-only w.r.t. chains; no
refit, no simulator. overwrites results/figures/05_emulator_mcmc/posterior_comparison/
fig_diag_marginal_*.pdf (and regenerates the trace/rank/corner + convergence CSVs
for those runs as an unavoidable side effect of _s3_diag.main).
"""
import os, sys, traceback
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import _s3_diag as D

ES = ("results/nn_es3000/stage3_emulator_mcmc/full", "results/nn_es3000/stage3_emulator_mcmc")
DEF = ("results/stage3_emulator_mcmc/full", "results/stage3_emulator_mcmc")


def main():
    for tid, (fam, cur, sim, rep) in enumerate(D.SPECS):
        D.FULL, D.OUTDIR = ES if fam == "nn" else DEF     # NN -> ES chains, GP -> default
        os.environ["SLURM_ARRAY_TASK_ID"] = str(tid)
        tag = f"{fam}_{cur}_sim{sim}_rep{rep}"
        print(f"=== tid={tid} {tag}  FULL={D.FULL} ===", flush=True)
        try:
            D.main()
        except Exception:
            print(f"[warn] {tag} failed; continuing:\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
