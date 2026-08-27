"""aggregate the six per-run diagnostics: table 1 + combined per-parameter CSV +
two cross-run figures (item 8). reads per-run outputs only; diagnostics are from the
full post-burn chains (4x500,000), computed in _s3_diag.py via az.summary."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTDIR = "results/stage3_emulator_mcmc"
FIGDIR = "results/figures/05_emulator_mcmc/convergence"
CM = 1 / 2.54
NAMES = [str(n) for n in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]
ORDER = ["gp_ratquad_sim2_rep5", "nn_nn_tuned_sim2_rep4", "gp_ratquad_sim58_rep5",
         "nn_nn_tuned_sim58_rep3", "gp_ratquad_sim74_rep2", "nn_nn_tuned_sim74_rep2"]
COL = dict(zip(ORDER, ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]))


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIGDIR}/{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    parts = [pd.read_csv(f"{OUTDIR}/convergence_by_parameter_{t}.csv") for t in ORDER]
    allp = pd.concat(parts, ignore_index=True)
    allp.to_csv(f"{OUTDIR}/convergence_by_parameter.csv", index=False)

    rows = [json.load(open(f"{OUTDIR}/diag_summary_{t}.json")) for t in ORDER]
    t1 = pd.DataFrame(rows)
    cols = ["family", "curve", "sim", "n_train", "acceptance", "mean_rhat", "max_rhat",
            "mean_ess_bulk", "min_ess_bulk", "mean_ess_tail", "min_ess_tail",
            "max_mcse_mean_frac_sd", "converged"]
    t1[["spec"] + cols].to_csv(f"{OUTDIR}/convergence_table1.csv", index=False)
    print("=== TABLE 1 (FULL post-burn 4x500,000; rank-normalised split R-hat) ===")
    with pd.option_context("display.width", 260):
        print(t1[["spec"] + cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    print("\n=== convergence verdict (R-hat<1.01 AND bulk&tail ESS>400) ===")
    for r in rows:
        print(f"  {r['spec']}: max_rhat={r['max_rhat']:.3f} min_ess_bulk={r['min_ess_bulk']:.0f} "
              f"min_ess_tail={r['min_ess_tail']:.0f} -> {'CONVERGED' if r['converged'] else 'NOT converged'}")

    # item 8a: R-hat per parameter
    fig, ax = plt.subplots(figsize=(20 * CM, 8.5 * CM), constrained_layout=True)
    for t in ORDER:
        d = allp[allp.spec == t].set_index("param").reindex(NAMES)
        ax.plot(range(31), d.r_hat, "o-", ms=3, lw=0.8, color=COL[t], label=t)
    ax.axhline(1.01, color="k", ls="--", lw=1.0)
    ax.set_yscale("log"); ax.set_ylabel("rank-normalised split R-hat (log)")
    ax.set_xticks(range(31)); ax.set_xticklabels(NAMES, rotation=90, fontsize=6)
    ax.legend(fontsize=5.6, frameon=False, ncol=3)
    ax.set_title("R-hat per parameter, six runs (dashed = 1.01)", fontsize=9)
    _save(fig, "fig_diag_rhat_all")

    # item 8b: bulk & tail ESS per parameter
    fig, axes = plt.subplots(2, 1, figsize=(20 * CM, 14 * CM), sharex=True, constrained_layout=True)
    for ax, c, lab in [(axes[0], "ess_bulk", "bulk ESS"), (axes[1], "ess_tail", "tail ESS")]:
        for t in ORDER:
            d = allp[allp.spec == t].set_index("param").reindex(NAMES)
            ax.plot(range(31), d[c], "o-", ms=3, lw=0.8, color=COL[t], label=t)
        ax.axhline(400, color="k", ls="--", lw=1.0)
        ax.set_yscale("log"); ax.set_ylabel(f"{lab} (log)")
    axes[0].legend(fontsize=5.6, frameon=False, ncol=3)
    axes[-1].set_xticks(range(31)); axes[-1].set_xticklabels(NAMES, rotation=90, fontsize=6)
    axes[0].set_title("Bulk and tail ESS per parameter, six runs (dashed = 400)", fontsize=9)
    _save(fig, "fig_diag_ess_all")
    print(f"\nwrote {OUTDIR}/convergence_table1.csv, convergence_by_parameter.csv, "
          f"fig_diag_rhat_all + fig_diag_ess_all")


if __name__ == "__main__":
    main()
