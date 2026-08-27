"""stage 5: diagnostics and comparison for the six emulator-MCMC runs, against Blake's reference
posterior and the prior.

reference = load_josh_reference(sim) — the inherited switched-simulator posterior, the same
source the stage-2 test design was subsampled from; prior = 20,000 draws from PRIORS. per
parameter per run it records rhat, ess_bulk, the Bevins eq.37 mean shift vs reference and
prior, the sd ratios, and the escape fractions. a per-run mechanism probe reports the
emulator logL at the reference mean and the accepted-sample logL inside vs outside the box
(GP fitted constant mean; NN out-of-box prediction range). writes comparison.csv and the
caterpillar and 1-D marginal figures.
"""
import json
import os
import sys

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from config import *
import nn_learning_curve as NLC
import _s3_emulator_wrappers as W
from _s2_josh_reference import load_josh_reference

FULL = "results/stage3_emulator_mcmc/full"
OUTDIR = "results/stage3_emulator_mcmc"
FIGDIR = "results/figures/results_chapter_v2"
SCRATCH = os.environ.get("STAGE5_SCRATCH", "results/stage3_emulator_mcmc/stage5_ref")
os.makedirs(FIGDIR, exist_ok=True)
BURN = 500_000
CM = 1 / 2.54
C_GP, C_NN, C_REF, C_PRIOR = "#0072B2", "#E69F00", "#000000", "#999999"

SPECS = [("gp", "ratquad", 2, 5), ("nn", "nn_tuned", 2, 4),
         ("gp", "ratquad", 58, 5), ("nn", "nn_tuned", 58, 3),
         ("gp", "ratquad", 74, 2), ("nn", "nn_tuned", 74, 2)]
NAMES = [str(n) for n in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]
RW = [i for i, n in enumerate(NAMES) if n.startswith("beta[")]     # 21 transmission RW steps


def reference(sim):
    z = load_josh_reference(sim, SCRATCH, verbose=False)
    return np.asarray(z["X"], np.float64)


def prior_draws(n=20000, seed=42):
    rng = np.random.default_rng(seed)
    lp = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS)
    S = []
    for _ in range(n):
        dct = {k: v.draw_from_prior(random_state=rng) for k, v in PRIORS.items()}
        S.append(lp.param_value_dict_to_array(dct))
    return np.asarray(S, np.float64)


GP_REP = {2: 5, 58: 5, 74: 2}      # selected GP ratquad rep per sim
NN_REP = {2: 4, 58: 3, 74: 2}      # selected NN tuned rep per sim


def main():
    refs = {s: reference(s) for s in (2, 58, 74)}
    prior = prior_draws()
    lo_hi = {s: NLC.lhs_bounds(s) for s in (2, 58, 74)}
    prior_mean, prior_sd = prior.mean(0), prior.std(0, ddof=1)

    rows, summary = [], []
    for family, curve, sim, rep in SPECS:
        tag = f"{family}_{curve}_sim{sim}_rep{rep}"
        rundir = f"{FULL}/{tag}"
        chains = [np.load(f"{rundir}/chain{ci}_full.npy") for ci in range(4)]
        post = np.stack([c[BURN:] for c in chains], 0).astype(np.float64)   # (4, 500000, 31)
        pooled = post.reshape(-1, 31)
        ref = refs[sim]; lo, hi = lo_hi[sim]
        ref_mean, ref_sd = ref.mean(0), ref.std(0, ddof=1)
        emu_mean, emu_sd = pooled.mean(0), pooled.std(0, ddof=1)

        # R-hat + bulk ESS per param (arviz wants (chain, draw))
        rhat = np.array([float(az.rhat(post[:, :, p])) for p in range(31)])
        ess = np.array([float(az.ess(post[:, :, p])) for p in range(31)])

        # escape per param
        below = (pooled < lo).mean(0); above = (pooled > hi).mean(0)
        outside = below + above

        # mechanism: emulator logL wrapper (mean only)
        # 300-epoch models intended here: stage-5 analyses the fixed-epoch stage-3 run, not ES-3000.
        loglik, wm = (W.build_gp_wrapper(curve, sim, rep) if family == "gp"
                      else W.build_nn_wrapper(sim, rep, model_dir="results/stage3_emulator_mcmc/models"))
        ll_at_refmean = float(loglik(ref_mean))
        thin = pooled[np.linspace(0, len(pooled) - 1, 20000).round().astype(int)]
        out_mask = np.any((thin < lo) | (thin > hi), axis=1)
        ll_thin = np.array([loglik(t) for t in thin])
        med_in = float(np.median(ll_thin[~out_mask])) if (~out_mask).any() else float("nan")
        med_out = float(np.median(ll_thin[out_mask])) if out_mask.any() else float("nan")
        if family == "gp":
            ck = torch.load(f"models_sweep_gp/gp_ratquad_sim{sim}_n10000_rep{rep}.pt",
                            map_location="cpu", weights_only=False)
            import gpytorch
            gp = W.GPModel(torch.tensor(np.asarray(ck["X_train_std"]), dtype=torch.float64),
                           torch.tensor(np.asarray(ck["y_train_std"]), dtype=torch.float64),
                           gpytorch.likelihoods.GaussianLikelihood().double(),
                           W.make_kernel("ratquad", 31).double()).double()
            gp.load_state_dict(ck["gp_state_dict"])
            const_raw = float(gp.mean_module.constant.detach()) * float(ck["y_std"]) + float(ck["y_mean"])
            mech_extra = dict(gp_fitted_const_raw=const_raw)
        else:
            mech_extra = dict(nn_outbox_ll_min=float(ll_thin[out_mask].min()) if out_mask.any() else float("nan"),
                              nn_outbox_ll_max=float(ll_thin[out_mask].max()) if out_mask.any() else float("nan"))

        for p in range(31):
            rows.append(dict(
                spec=tag, family=family, curve=curve, sim=sim, rep=rep, param=NAMES[p],
                is_rw=(p in RW), rhat=rhat[p], ess_bulk=ess[p],
                mean_shift_ref=(emu_mean[p] - ref_mean[p]) / ref_sd[p],
                mean_shift_prior=(emu_mean[p] - prior_mean[p]) / prior_sd[p],
                sd_ratio_ref=emu_sd[p] / ref_sd[p], sd_ratio_prior=emu_sd[p] / prior_sd[p],
                frac_outside=outside[p], frac_below_lo=below[p], frac_above_hi=above[p]))

        ms_ref = np.abs((emu_mean - ref_mean) / ref_sd)
        ms_pri = np.abs((emu_mean - prior_mean) / prior_sd)
        closer = "PRIOR" if np.median(ms_pri) < np.median(ms_ref) else "reference"
        summary.append(dict(spec=tag, family=family, sim=sim,
                            worst_rhat=float(rhat.max()), min_ess=float(ess.min()),
                            converged=bool(rhat.max() < 1.01),
                            max_ms_ref=float(ms_ref.max()), med_ms_ref=float(np.median(ms_ref)),
                            max_ms_prior=float(ms_pri.max()), med_ms_prior=float(np.median(ms_pri)),
                            sdr_ref_min=float((emu_sd/ref_sd).min()), sdr_ref_max=float((emu_sd/ref_sd).max()),
                            sdr_ref_median=float(np.median(emu_sd/ref_sd)),
                            sdr_prior_min=float((emu_sd/prior_sd).min()), sdr_prior_max=float((emu_sd/prior_sd).max()),
                            sdr_prior_median=float(np.median(emu_sd/prior_sd)),
                            frac_outside_any=float(np.any((pooled<lo)|(pooled>hi),axis=1).mean()),
                            rw_frac_out=float(outside[RW].mean()),
                            nonrw_frac_out=float(np.delete(outside, RW).mean()),
                            closer_to=closer, ll_at_refmean=ll_at_refmean,
                            med_ll_in=med_in, med_ll_out=med_out, **mech_extra))
        print(f"[{tag}] rhat_max={rhat.max():.3f} ess_min={ess.min():.0f} "
              f"med|ms_ref|={np.median(ms_ref):.2f} med|ms_prior|={np.median(ms_pri):.2f} "
              f"-> closer to {closer}; frac_out={summary[-1]['frac_outside_any']:.3f} "
              f"(RW {outside[RW].mean():.3f} vs non-RW {np.delete(outside,RW).mean():.3f}); "
              f"llrefmean={ll_at_refmean:.0f} med_in={med_in:.0f} med_out={med_out:.0f} "
              f"{mech_extra}", flush=True)

    pd.DataFrame(rows).to_csv(f"{OUTDIR}/comparison.csv", index=False)
    pd.DataFrame(summary).to_csv(f"{OUTDIR}/comparison_summary.csv", index=False)
    make_figures(pd.DataFrame(rows), refs, prior, lo_hi)
    print(f"\nwrote {OUTDIR}/comparison.csv + comparison_summary.csv + figures", flush=True)


def make_figures(df, refs, prior, lo_hi):
    # caterpillar: one figure per dataset, 31 mean shifts vs ref, GP vs NN, +/-1 band
    for sim in (74, 58, 2):
        fig, ax = plt.subplots(figsize=(18 * CM, 7.5 * CM), constrained_layout=True)
        ax.axhspan(-1, 1, color="0.85", alpha=0.6, zorder=0)
        ax.axhline(0, color="0.4", lw=0.8)
        ax.axhline(1, color="0.4", ls="--", lw=0.7); ax.axhline(-1, color="0.4", ls="--", lw=0.7)
        for fam, col, dx in [("gp", C_GP, -0.18), ("nn", C_NN, 0.18)]:
            d = df[(df.sim == sim) & (df.family == fam)].sort_values("param",
                    key=lambda s: [NAMES.index(x) for x in s])
            ax.scatter(np.arange(31) + dx, d.mean_shift_ref, s=20, color=col,
                       label=("GP ratquad" if fam == "gp" else "NN tuned"))
        ax.set_ylabel("posterior mean shift from reference (ref SD units)")
        ax.set_title(f"Synthetic dataset {sim} — standardised mean shift (±1 band = Bevins acceptable)",
                     fontsize=9)
        ax.set_xticks(range(31)); ax.set_xticklabels(NAMES, rotation=90, fontsize=6)
        ax.legend(fontsize=7.5, frameon=False, loc="upper right")
        for ext in ("pdf", "png"):
            fig.savefig(f"results/figures/99_superseded/fig_emulator_caterpillar_sim{sim}.{ext}",
                        dpi=300 if ext == "png" else None, bbox_inches="tight")
        plt.close(fig)

    # top-6 mean-shift params: marginal overlays (ref + GP + NN + prior), per sim
    top6 = (df.groupby("param").mean_shift_ref.apply(lambda s: s.abs().max())
            .sort_values(ascending=False).head(6).index.tolist())
    print("top-6 mean-shift params:", top6)
    idx6 = [NAMES.index(p) for p in top6]
    for sim in (74, 58, 2):
        fig, axes = plt.subplots(2, 3, figsize=(20 * CM, 12 * CM), constrained_layout=True)
        ref = refs[sim]; lo, hi = lo_hi[sim]
        gp = np.load(f"{FULL}/gp_ratquad_sim{sim}_rep{GP_REP[sim]}/posterior_thinned.npy")
        nn = np.load(f"{FULL}/nn_nn_tuned_sim{sim}_rep{NN_REP[sim]}/posterior_thinned.npy")
        for ax, p, nm in zip(axes.ravel(), idx6, top6):
            for data, col, lab in [(ref[:, p], C_REF, "reference"), (prior[:, p], C_PRIOR, "prior"),
                                   (gp[:, p], C_GP, "GP"), (nn[:, p], C_NN, "NN")]:
                ax.hist(data, bins=60, density=True, histtype="step", color=col, lw=1.4, label=lab)
            ax.axvline(lo[p], color="0.5", ls=":", lw=0.8); ax.axvline(hi[p], color="0.5", ls=":", lw=0.8)
            ax.set_title(nm, fontsize=8); ax.set_yticks([])
        axes[0, 0].legend(fontsize=6.5, frameon=False)
        # (top title intentionally omitted — marginal figures carry no suptitle)
        for ext in ("pdf", "png"):
            fig.savefig(f"results/figures/05_emulator_mcmc/posterior_comparison/fig_emulator_marginals_sim{sim}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
