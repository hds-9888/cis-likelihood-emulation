"""regenerate every chapter-4 exhibit whose NN values come from the fixed-epoch ensembles, using
the early-stopping 3000-epoch ensembles (models/nn_es3000/) instead. GP values are unchanged
throughout — every GP number is loaded through the original make_results_ch_figs loaders from the
same source CSVs, so the GP curves are identical by construction and a drift check verifies it.

read-only w.r.t. all scores and chains (retrains nothing, runs no simulator); resume-safe (each
item skips if its output exists); writes only under results/nn_es3000/. covers figures 4.1/4.2,
the KL figure and table, the NN marginal and trace figures, tables 4.1/4.2 NN rows, the drift
check, and a chapter4_numbers.md of old vs new.

the KL figure is kept in nats (0.5*sd_delta^2) and not converted; fig42_kl.csv also stores a bits
estimator, which this figure does not use.
"""
import os, sys, json, traceback
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_results_ch_figs as R          # reuse style + GP loaders + exact layout

# capture the original callables once, before any patching, so the ES wrappers
# (and the numbers file's "old" columns) always reach the unpatched loaders and
# never call themselves. every wrapper asserts this below.
_ORIG_prior = R.load_prior_perdesign
_ORIG_post = R.load_post_perrep
_ORIG_save = R.save

ESD = "results/nn_es3000"
OUT = f"{ESD}/figures"
ORIG = "results/figures/results_chapter_v2"      # drift baseline (original plotdata)
NUMBERS = f"{ESD}/chapter4_numbers.md"
TMAP = {"tuned": "nn_tuned", "div": "nn_diversified"}
NNCLS = ["nn_tuned", "nn_diversified"]
os.makedirs(OUT, exist_ok=True)


def _done(path):
    if os.path.exists(path):
        print(f"[skip] exists: {path}", flush=True); return True
    return False


# ES-substituted data loaders (GP rows unchanged; NN rows -> ES)
def es_prior_perdesign():
    assert _ORIG_prior is not es_prior_perdesign, "captured original was rebound to the patch"
    base = _ORIG_prior()                                  # GP + original NN (unpatched)
    gp = base[~base.cls.isin(NNCLS)].copy()               # GP unchanged
    f = pd.read_csv(f"{ESD}/fig41_nrmse.csv")
    nn = pd.DataFrame(dict(sim=f.sim.astype(int), cls=f.type.map(TMAP),
                           n_train=f.n_train.astype(int), rep=f.rep.astype(int),
                           nrmse=f.ext_nrmse.astype(float)))
    return pd.concat([gp, nn], ignore_index=True)


def es_post_perrep():
    assert _ORIG_post is not es_post_perrep, "captured original was rebound to the patch"
    base = _ORIG_post()                                  # unpatched
    gp = base[~base.cls.isin(NNCLS)].copy()               # GP unchanged
    f = pd.read_csv(f"{ESD}/fig42_kl.csv")
    nn = pd.DataFrame(dict(sim=f.sim.astype(int), cls=f.curve.astype(str),
                           rep=f.rep.astype(int),
                           post_err=f.sd_delta_over_post_denom.astype(float),
                           sd_delta=f.sd_delta.astype(float)))
    return pd.concat([gp, nn], ignore_index=True)


# exhibits 1-3 (figs)
def figs_123():
    R.load_prior_perdesign = es_prior_perdesign
    R.load_post_perrep = es_post_perrep
    R.OUT = OUT                                            # plotdata_figN.csv land in OUT

    def es_save(fig, name):
        assert _ORIG_save is not es_save, "captured original was rebound to the patch"
        fig.savefig(f"{OUT}/{name}_es.pdf", bbox_inches="tight")
        fig.savefig(f"{OUT}/{name}_es.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {OUT}/{name}_es.pdf", flush=True)
    R.save = es_save

    if not _done(f"{OUT}/fig1_prior_nrmse_vs_n_es.pdf"):
        print("FIG 4.1", flush=True); R.fig1()
    if not _done(f"{OUT}/fig2_posterior_error_by_class_es.pdf"):
        print("FIG 4.2", flush=True); R.fig2()
    if not _done(f"{OUT}/fig4_kl_nats_es.pdf"):
        print("KL FIG", flush=True); R.fig4()


# drift check
def drift_check():
    out = f"{OUT}/gp_drift_check.csv"
    rows, worst = [], 0.0
    specs = [("plotdata_fig1.csv", "nrmse", ["sim", "cls", "n_train", "rep"]),
             ("plotdata_fig2.csv", "post_err_median", ["sim", "cls"]),
             ("plotdata_fig4.csv", "kl_nats_median", ["sim", "cls"])]
    for fname, val, keys in specs:
        o = pd.read_csv(f"{ORIG}/{fname}"); n = pd.read_csv(f"{OUT}/{fname}")
        for df in (o, n):
            if val not in df.columns:            # fig1 uses 'nrmse'; keep only rows where present
                pass
        o = o[o.cls.isin(R.CLASSES) & ~o.cls.isin(NNCLS)]     # GP rows only
        n = n[n.cls.isin(R.CLASSES) & ~n.cls.isin(NNCLS)]
        o = o.dropna(subset=[val]); n = n.dropna(subset=[val])
        m = o.merge(n, on=keys, suffixes=("_orig", "_new"))
        for cls in sorted(m.cls.unique()):
            for sim in sorted(m.sim.unique()):
                sub = m[(m.cls == cls) & (m.sim == sim)]
                if not len(sub):
                    continue
                d = float(np.max(np.abs(sub[f"{val}_orig"].to_numpy()
                                        - sub[f"{val}_new"].to_numpy())))
                worst = max(worst, d)
                rows.append(dict(figure=fname, kernel=cls, sim=sim,
                                 quantity=val, n_points=len(sub), max_abs_diff=d))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n=== GP DRIFT CHECK -> {out} ===", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    if worst > 1e-9:
        print(f"\n*** GP DRIFT DETECTED: max abs diff {worst:.3e} > 1e-9. "
              f"NN values cannot be trusted -- STOP and investigate. ***", flush=True)
    else:
        print(f"\nGP drift OK: max abs diff {worst:.3e} <= 1e-9 across all kernels/datasets.", flush=True)
    return worst


# exhibit 4: NN marginal + trace figs
def nn_marginals_traces():
    import _s3_diag as D
    D.FULL = f"{ESD}/stage3_emulator_mcmc/full"
    D.OUTDIR = f"{ESD}/stage3_emulator_mcmc"
    D.FIGDIR = OUT
    # BURN left at _s3_diag's module default (500_000): chain*_full.npy are the FULL
    # 1,000,000-iter chains (500k burn-in + 500k post-burn), so the burn-in must be discarded.
    for tid in (1, 3, 5):                                  # SPECS NN rows: nn_tuned sim 2/58/74
        fam, cur, sim, rep = D.SPECS[tid]
        tag = f"{fam}_{cur}_sim{sim}_rep{rep}"
        marker = f"{OUT}/posterior_comparison/fig_diag_marginal_{tag}.pdf"
        if _done(marker):
            continue
        try:
            os.environ["SLURM_ARRAY_TASK_ID"] = str(tid)
            print(f"--- NN diag {tag} (ES chains, BURN={D.BURN}) ---", flush=True)
            D.main()
        except Exception:
            print(f"[warn] NN diag {tag} failed; continuing:\n{traceback.format_exc()}", flush=True)


# exhibit 5: table 4.1 + table 4.2
def tables_41_42():
    """table 4.1 (convergence) + table 4.2 (medians/95% CI), NN ES rows only."""
    from _s2_josh_reference import load_josh_reference
    SCRATCH = os.environ.get("STAGE5_SCRATCH", f"{ESD}/stage3_emulator_mcmc/ref_cache")
    NAMES = [str(x) for x in np.load("results/stage2_posterior/test_design_sim74.npz")["names"]]
    RUNS = [(74, 2), (58, 3), (2, 4)]                     # nn_tuned rep per sim
    t41 = f"{OUT}/table_41_convergence_nn_es.csv"
    t42 = f"{OUT}/table_42_medians_ci_nn_es.csv"
    if _done(t41) and _done(t42):
        return
    import arviz as az
    r41, r42 = [], []
    for sim, rep in RUNS:
        tag = f"nn_nn_tuned_sim{sim}_rep{rep}"
        d = f"{ESD}/stage3_emulator_mcmc/full/{tag}"
        try:
            BURN = 500_000    # discard the 500k-iter burn-in (chains are full 1M-iter; matches _s4/_s3)
            chains = np.stack([np.load(f"{d}/chain{c}_full.npy")[BURN:].astype(np.float64) for c in range(4)], 0)
            idata = az.from_dict(posterior={NAMES[p]: chains[:, :, p] for p in range(31)})
            summ = az.summary(idata, round_to=None).reindex(NAMES)
            r41.append(dict(sim=sim, rep=rep, run=tag,
                            max_rhat=float(summ.r_hat.max()), mean_rhat=float(summ.r_hat.mean()),
                            min_ess_bulk=float(summ.ess_bulk.min()), min_ess_tail=float(summ.ess_tail.min()),
                            mean_ess_bulk=float(summ.ess_bulk.mean()), mean_ess_tail=float(summ.ess_tail.mean())))
            ref = np.asarray(load_josh_reference(sim, SCRATCH, verbose=False)["X"], np.float64)
            pooled = chains.reshape(-1, 31)
            for p, nm in enumerate(NAMES):
                mlo, mmd, mhi = np.percentile(pooled[:, p], [2.5, 50, 97.5])
                rlo, rmd, rhi = np.percentile(ref[:, p], [2.5, 50, 97.5])
                overlap = not (mhi < rlo or rhi < mlo)
                r42.append(dict(sim=sim, rep=rep, param=nm,
                                nn_median=mmd, nn_ci_lo=mlo, nn_ci_hi=mhi,
                                ref_median=rmd, ref_ci_lo=rlo, ref_ci_hi=rhi, ci_overlap=overlap))
        except Exception:
            print(f"[warn] tables for {tag} failed; continuing:\n{traceback.format_exc()}", flush=True)
    if r41:
        pd.DataFrame(r41).to_csv(t41, index=False); print(f"  wrote {t41}", flush=True)
    if r42:
        pd.DataFrame(r42).to_csv(t42, index=False); print(f"  wrote {t42}", flush=True)


# chapter4_numbers.md
def _med_range(df, val):
    g = df.groupby(["type", "sim"])[val].agg(["median", "min", "max"]).reset_index()
    return g


def numbers_md():
    if _done(NUMBERS):
        return
    L = ["# Chapter 4 — NN emulator numbers: fixed-epoch (old) vs ES 3000-epoch (new)\n",
         "GP values are unchanged and not listed. Every value cites source file + column. "
         "Old = fixed-epoch (retrained, 300-epoch) ensembles; New = early-stopping 3000-epoch ensembles.\n"]

    # 1. prior-space NRMSE (fig 4.1), median + range over 5 designs, per type per sim
    # must use the captured original loader: numbers_md runs after figs_123() has
    # rebound R.load_prior_perdesign to the ES version, so R.load_* would return new data.
    old = _ORIG_prior(); old = old[old.cls.isin(NNCLS)].copy()
    old["type"] = old.cls.map({v: k for k, v in TMAP.items()})
    new = pd.read_csv(f"{ESD}/fig41_nrmse.csv")
    L.append("\n## 1. Prior-space NRMSE (Figure 4.1) — median [min, max] over 5 designs\n")
    L.append("Source OLD: results/nn_learning_curve/raw_sim{S}.csv col `ext_val_nrmse_lhs`. "
             "Source NEW: results/nn_es3000/fig41_nrmse.csv col `ext_nrmse`.\n")
    L.append("| type | sim | n | OLD median [min,max] | NEW median [min,max] |")
    L.append("|---|---|---|---|---|")
    for typ in ("tuned", "div"):
        for sim in (74, 58, 2):
            for n in (500, 1000, 5000, 10000):
                o = old[(old.type == typ) & (old.sim == sim) & (old.n_train == n)]["nrmse"]
                e = new[(new.type == typ) & (new.sim == sim) & (new.n_train == n)]["ext_nrmse"]
                if len(o) and len(e):
                    L.append(f"| {typ} | {sim} | {n} | {o.median():.4f} [{o.min():.4f},{o.max():.4f}] "
                             f"| {e.median():.4f} [{e.min():.4f},{e.max():.4f}] |")

    # 2. posterior-region error SD/range (fig 4.2), per type per sim
    po = _ORIG_post(); po = po[po.cls.isin(NNCLS)].copy()      # captured original (old data)
    po["type"] = po.cls.map({v: k for k, v in TMAP.items()})
    pn = pd.read_csv(f"{ESD}/fig42_kl.csv")
    L.append("\n## 2. Posterior-region error SD(ΔlogL)/range (Figure 4.2) — median [min,max] over 5 designs\n")
    L.append("Source OLD: results/posterior_chi2_table.csv (scope=per_rep) col `sd_delta_over_post_denom`. "
             "Source NEW: results/nn_es3000/fig42_kl.csv col `sd_delta_over_post_denom`.\n")
    L.append("| type | sim | OLD median [min,max] | NEW median [min,max] |")
    L.append("|---|---|---|---|")
    for typ in ("tuned", "div"):
        for sim in (74, 58, 2):
            o = po[(po.type == typ) & (po.sim == sim)]["post_err"]
            e = pn[(pn.type == typ) & (pn.sim == sim)]["sd_delta_over_post_denom"]
            if len(o) and len(e):
                L.append(f"| {typ} | {sim} | {o.median():.2f} [{o.min():.2f},{o.max():.2f}] "
                         f"| {e.median():.2f} [{e.min():.2f},{e.max():.2f}] |")

    # 3. KL in NATS (fig 4.4) = 0.5*sd_delta^2
    L.append("\n## 3. KL divergence (NATS) = 0.5·sd_delta² (Figure 4.4) — median [min,max] over 5 designs\n")
    L.append("Unit: NATS (the original figure's unit; 1-nat Bevins threshold). Source OLD: "
             "results/posterior_chi2_table.csv col `sd_delta`; NEW: results/nn_es3000/fig42_kl.csv col `sd_delta`. "
             "Both converted identically: kl_nats = 0.5*sd_delta**2.\n")
    L.append("| type | sim | OLD nats median [min,max] | NEW nats median [min,max] |")
    L.append("|---|---|---|---|")
    for typ in ("tuned", "div"):
        for sim in (74, 58, 2):
            o = 0.5 * po[(po.type == typ) & (po.sim == sim)]["sd_delta"].to_numpy() ** 2
            e = 0.5 * pn[(pn.type == typ) & (pn.sim == sim)]["sd_delta"].to_numpy() ** 2
            if len(o) and len(e):
                L.append(f"| {typ} | {sim} | {np.median(o):,.0f} [{o.min():,.0f},{o.max():,.0f}] "
                         f"| {np.median(e):,.0f} [{e.min():,.0f},{e.max():,.0f}] |")

    # 4. MCMC diagnostics (tables 4.1/4.2), NN tuned, one rep per sim
    mc = pd.read_csv(f"{ESD}/mcmc_comparison.csv")
    L.append("\n## 4. Stage-4 MCMC on NN (tuned) — old vs new, one run per sim\n")
    L.append("Source: results/nn_es3000/mcmc_comparison.csv (cols `*_retrained` = OLD, `*_es` = NEW). "
             "Tail ESS from results/nn_es3000/diag_{retrained_300ep,es_3000ep}_sim{S}_rep{r}.json col `min_ess_tail`.\n")
    L.append("| sim | rep | quantity | OLD | NEW |")
    L.append("|---|---|---|---|---|")
    for _, r in mc.iterrows():
        sim, rep = int(r["sim"]), int(r["rep"])
        try:
            do = json.load(open(f"{ESD}/diag_retrained_300ep_sim{sim}_rep{rep}.json"))
            de = json.load(open(f"{ESD}/diag_es_3000ep_sim{sim}_rep{rep}.json"))
            tail_o, tail_e = do.get("min_ess_tail"), de.get("min_ess_tail")
        except Exception:
            tail_o = tail_e = None
        L.append(f"| {sim} | {rep} | max R-hat | {r['max_rhat_retrained']:.3f} | {r['max_rhat_es']:.3f} |")
        L.append(f"| {sim} | {rep} | min ESS bulk | {r['min_ess_bulk_retrained']:.0f} | {r['min_ess_bulk_es']:.0f} |")
        if tail_o is not None:
            L.append(f"| {sim} | {rep} | min ESS tail | {tail_o:.0f} | {tail_e:.0f} |")
        L.append(f"| {sim} | {rep} | CI overlap /31 | {int(r['ci_overlap_retrained'])} | {int(r['ci_overlap_es'])} |")
        L.append(f"| {sim} | {rep} | chains reaching +logL | {int(r['pos_loglik_chains_retrained'])} "
                 f"| {int(r['pos_loglik_chains_es'])} |")
        L.append(f"| {sim} | {rep} | KL vs ref (nats) | {r['kl_vs_ref_nats_retrained']:,.0f} "
                 f"| {r['kl_vs_ref_nats_es']:,.0f} |")

    with open(NUMBERS, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"  wrote {NUMBERS}", flush=True)


def main():
    print("=== Chapter-4 ES regeneration ===", flush=True)
    figs_123()                                            # exhibits 1-3
    drift = drift_check()                                  # GP identity gate
    numbers_md()                                           # numbers file (CSV-based; robust)
    tables_41_42()                                         # exhibit 5 (chains)
    nn_marginals_traces()                                  # exhibit 4 (chains)
    print(f"\n=== DONE (GP drift worst = {drift:.3e}) ===", flush=True)


if __name__ == "__main__":
    main()
