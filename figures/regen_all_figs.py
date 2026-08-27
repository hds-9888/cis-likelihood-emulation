"""regenerate the ten dissertation figures as vector PDFs under figures/, applying
one shared style (_fig_common_style) without editing each source script.

mechanism: matplotlib Figure.savefig is monkeypatched to capture (fig, intended_path)
rather than write while a source script runs — so each script runs unmodified and
produces its figure(s); we then restore the real savefig, restyle the right figure,
and save it to figures/<content_name>.pdf.

widths: all full-width (6.3in), aspect preserved. step-4 check: any PDF > 5 MB is
re-saved with rasterised data layers (vector axes/text kept).
"""
import os, sys, importlib, importlib.util, traceback
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import _fig_common_style as S
S.apply()
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

OUTDIR = "figures"; os.makedirs(OUTDIR, exist_ok=True)
_ORIG_SAVEFIG = Figure.savefig          # keep the real one for finalize()
_CAP = []
def _cap_savefig(self, fname, *a, **k):
    _CAP.append((self, str(fname)))     # capture only; do not write the script's own file


def capture_on():  Figure.savefig = _cap_savefig
def capture_off(): Figure.savefig = _ORIG_SAVEFIG


def pick(keyword, avoid=None):
    c = [f for (f, p) in _CAP if keyword in p and (avoid is None or avoid not in p)]
    return c[-1] if c else None


def run_file(path):
    spec = importlib.util.spec_from_file_location(
        "_fx_" + os.path.basename(path).replace(".", "_"), path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def import_call(modname, fn, argv=None):
    old = sys.argv
    if argv is not None: sys.argv = argv
    try:
        m = importlib.import_module(modname); getattr(m, fn)()
    finally:
        sys.argv = old


def _marginals():
    os.environ["SLURM_ARRAY_TASK_ID"] = "2"          # _s3_diag SPECS[2] = ("gp","ratquad",58,5)
    import_call("_s3_diag", "main", ["_s3_diag", "2"])


def _marginals_nn_sim2():
    # the default _s3_diag.FULL holds the retrained (300-epoch) sim2 run
    # (ensemble: none); the ES 3000-epoch chains live under results/nn_es3000/.
    # redirect FULL/OUTDIR so the marginals are the ES version, not retrained.
    import _s3_diag as _d
    _d.FULL = "results/nn_es3000/stage3_emulator_mcmc/full"
    _d.OUTDIR = "results/nn_es3000/stage3_emulator_mcmc"
    os.environ["SLURM_ARRAY_TASK_ID"] = "1"          # _s3_diag SPECS[1] = ("nn","nn_tuned",2,4)
    import_call("_s3_diag", "main", ["_s3_diag", "1"])


# appendix marginals (non-converged runs). GP -> default chains; NN -> ES chains,
#     redirected like _marginals_nn_sim2. the chapter-4 _marginals (index 2) is untouched.
def _marginals_gp_sim2():
    os.environ["SLURM_ARRAY_TASK_ID"] = "0"          # _s3_diag SPECS[0] = ("gp","ratquad",2,5)
    import_call("_s3_diag", "main", ["_s3_diag", "0"])


def _marginals_gp_sim74():
    os.environ["SLURM_ARRAY_TASK_ID"] = "4"          # _s3_diag SPECS[4] = ("gp","ratquad",74,2)
    import_call("_s3_diag", "main", ["_s3_diag", "4"])


def _marginals_nn_sim58():
    import _s3_diag as _d
    _d.FULL = "results/nn_es3000/stage3_emulator_mcmc/full"
    _d.OUTDIR = "results/nn_es3000/stage3_emulator_mcmc"
    os.environ["SLURM_ARRAY_TASK_ID"] = "3"          # _s3_diag SPECS[3] = ("nn","nn_tuned",58,3)
    import_call("_s3_diag", "main", ["_s3_diag", "3"])


def _marginals_nn_sim74():
    import _s3_diag as _d
    _d.FULL = "results/nn_es3000/stage3_emulator_mcmc/full"
    _d.OUTDIR = "results/nn_es3000/stage3_emulator_mcmc"
    os.environ["SLURM_ARRAY_TASK_ID"] = "5"          # _s3_diag SPECS[5] = ("nn","nn_tuned",74,2)
    import_call("_s3_diag", "main", ["_s3_diag", "5"])


def _es_loaders():
    """point make_results_ch_figs's NN data loaders at the ES 3000-epoch scores
    (GP rows unchanged), so fig1/fig2/fig4 render ES data and still get the house
    style via S.finalize. idempotent; _regen_ch4_es captured the originals at import."""
    import _regen_ch4_es as E
    import make_results_ch_figs as R
    R.load_prior_perdesign = E.es_prior_perdesign
    R.load_post_perrep = E.es_post_perrep


def _fig1_es(): _es_loaders(); import_call("make_results_ch_figs", "fig1")
def _fig2_es(): _es_loaders(); import_call("make_results_ch_figs", "fig2")
def _fig4_es(): _es_loaders(); import_call("make_results_ch_figs", "fig4")


# (label, runner-thunk, capture-keyword, avoid-substr, output-basename)
SPECS = [
    # Figure 3.1 (synthetic-dataset trajectories) is produced directly by
    # `python _fig_data_trajectories.py` -> figures/fig_synthetic_trajectories.pdf, so it is
    # not driven/restyled here (it has its own precise dated-axis layout).
    ("GP 1-D regression", lambda: import_call("make_gp_intro_figure", "main", ["make_gp_intro_figure"]),
     "gp_intro", None, "fig_gp_regression_1d"),
    ("MLP schematic", lambda: import_call("make_mlp_schematic", "main", ["make_mlp_schematic"]),
     "mlp_schematic", None, "fig_mlp_schematic"),
    ("NN ensemble", lambda: import_call("make_nn_ensemble_intro_figure", "main", ["make_nn_ensemble_intro_figure"]),
     "nn_ensemble_intro", "smoke", "fig_nn_ensemble"),
    ("learning curves", _fig1_es,
     "fig1_prior_nrmse", None, "fig_learning_curves"),
    ("posterior-region error", _fig2_es,
     "fig2_posterior_error", None, "fig_posterior_region_error"),
    ("KL divergence", _fig4_es,
     "fig4_kl", None, "fig_kl_divergence"),
    ("marginals sim58 GP", _marginals, "fig_diag_marginal", None, "fig_marginal_posteriors_sim58"),
    ("marginals sim2 NN", _marginals_nn_sim2, "fig_diag_marginal", None,
     "fig_marginal_posteriors_nn_sim2"),
    ("marginals gp sim2", _marginals_gp_sim2, "fig_diag_marginal", None,
     "fig_marginal_posteriors_gp_sim2"),
    ("marginals gp sim74", _marginals_gp_sim74, "fig_diag_marginal", None,
     "fig_marginal_posteriors_gp_sim74"),
    ("marginals nn sim58", _marginals_nn_sim58, "fig_diag_marginal", None,
     "fig_marginal_posteriors_nn_sim58"),
    ("marginals nn sim74", _marginals_nn_sim74, "fig_diag_marginal", None,
     "fig_marginal_posteriors_nn_sim74"),
    ("computational cost", lambda: run_file("_fig_computational_cost_es.py"),
     "fig_computational_cost", None, "fig_computational_cost"),
    ("prior accuracy 10k", lambda: run_file("_fig_prior_accuracy_10k.py"),
     "fig_prior_accuracy_10k", None, "fig_prior_accuracy_10k"),
    ("LHS strata vs dimension", lambda: run_file("figures/lhs_dimensionality.py"),
     "lhs_dimensionality", None, "fig_lhs_strata_dimension"),
]


def main():
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    results = []
    for label, thunk, kw, avoid, out in SPECS:
        if only and out != only:
            continue
        try:                                          # reset global torch dtype (make_gp_intro sets float64)
            import torch; torch.set_default_dtype(torch.float32)
        except Exception:
            pass
        _CAP.clear(); S.apply(); capture_on()
        out_pdf = f"{OUTDIR}/{out}.pdf"
        script_err = None
        try:
            thunk()
        except Exception as e:
            script_err = e                            # a script may raise after saving (e.g. stats its own file)
        capture_off()
        fig = pick(kw, avoid)                          # finalize from the captured figure regardless
        if fig is None:
            results.append((out, f"ERROR (no figure captured): {script_err}", 0))
            print(f"[FAIL] {label}: no fig captured for '{kw}' (script_err={script_err})", flush=True)
            if script_err: traceback.print_exception(type(script_err), script_err, script_err.__traceback__)
            continue
        try:
            sz = S.finalize(fig, out_pdf)
            if sz > 5_000_000:                        # step 4: rasterise heavy layers, keep vector axes/text
                sz = S.finalize(fig, out_pdf, rasterize=True)
                note = "OK (rasterised, was >5MB)"
            else:
                note = "OK" + (" (script raised post-save, ignored)" if script_err else "")
            results.append((out, note, sz))
            print(f"[OK]   {label:26s} -> {out_pdf}  {sz/1024:.1f} KB  {note}", flush=True)
        except Exception as e:
            results.append((out, f"ERROR (finalize): {e}", 0))
            print(f"[FAIL] {label}: finalize {e}", flush=True); traceback.print_exc()

    print("\n===== SUMMARY =====")
    for out, status, sz in results:
        print(f"  {(out+'.pdf'):40s} {sz/1024:9.1f} KB   {status}")
    ok = sum(1 for _, s, _ in results if s.startswith("OK"))
    print(f"\n{ok}/10 figures written to {OUTDIR}/")


if __name__ == "__main__":
    main()
