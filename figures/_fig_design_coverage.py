"""design coverage of the posterior: 6-panel figure (2 rows x 3 datasets) + table.
row 1: histogram of true log-likelihood at the 10,000 design points, full linear range, with
the reference posterior loglik as a grey band (min..max) and black median line - a thin sliver
at the right edge. row 2: same zoomed to the upper tail (best 1% of design points to just past
the reference max) so the near-miss is visible. two linear panels, no log axis (McKinley/
Williamson device). read-only apart from the figure/table/CSV. no simulator.
"""
import sys; sys.path.insert(0, ".")
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2
from scipy.spatial import cKDTree
from scipy.special import gammaln
from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS
import nn_learning_curve as NLC

OUT = "results/figures/08_design_coverage"; os.makedirs(OUT, exist_ok=True)
CM = 1 / 2.54; D = 31; CHI2_95 = chi2.ppf(0.95, D); LN10 = np.log(10)
lp = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS); GROUPS = list(lp._model_params.items())


def logprior(X):
    X = np.asarray(X, float); out = np.empty(len(X))
    for j, x in enumerate(X):
        tot = 0.0; idx = 0
        for _, cfg in GROUPS:
            n = len(cfg); tot += cfg.log_prior_jacobian(x[idx:idx + n]); idx += n
        out[j] = tot
    return out


SIMS = (74, 58, 2); DAT = {}
for s in SIMS:
    pool = pd.read_csv(f"data/lhs_train_sim{s}_n10000.csv", float_precision="round_trip")
    names = list(pool.columns[:31])
    Xp = pool[names].to_numpy(); llp = pool["log_likelihood"].to_numpy(); lpostp = pool["log_posterior"].to_numpy()
    z = np.load(f"results/stage3_emulator_mcmc/ref_cache/josh_ref_sim{s}.npz", allow_pickle=True)
    Xr = z["X"].astype(float); lpostr = z["real_logpost"].astype(float); llr = lpostr - logprior(Xr)
    lo, hi = map(np.asarray, NLC.lhs_bounds(s))
    mean_r = Xr.mean(0); sd_r = Xr.std(0, ddof=1); cov = np.cov(Xr.T); covinv = np.linalg.inv(cov)
    p025, p975 = np.percentile(Xr, [2.5, 97.5], 0)
    c5, c50 = np.percentile(lpostr, [5, 50])
    inmarg = (Xp >= p025) & (Xp <= p975)
    m2p = (((Xp - mean_r) @ covinv) * (Xp - mean_r)).sum(1)
    dnn = cKDTree(Xp / sd_r).query(Xr / sd_r)[0]; drr = cKDTree(Xr / sd_r).query(Xr / sd_r, k=2)[0][:, 1]
    sign, logdet = np.linalg.slogdet(cov)
    log10_ratio = (((D / 2) * np.log(np.pi) - gammaln(D / 2 + 1) + D * np.log(np.sqrt(CHI2_95)) + 0.5 * logdet) / LN10
                   - np.log10(hi - lo).sum())
    DAT[s] = dict(llp=llp, llr=llr, rmin=llr.min(), rmax=llr.max(), rmed=np.median(llr),
                  best=llp.max(), p99=np.percentile(llp, 99),
                  n_in_band=int(((llp >= llr.min()) & (llp <= llr.max())).sum()),
                  gap=float(llr.min() - llp.max()),
                  a5=int((lpostp >= c5).sum()), a50=int((lpostp >= c50).sum()),
                  b=int(inmarg.all(1).sum()), bmed=int(np.median(inmarg.sum(1))),
                  c=int((m2p < CHI2_95).sum()), nn_d=float(np.median(dnn)), nn_r=float(np.median(drr)),
                  log10_ratio=float(log10_ratio))

# figure
BAR = "black"; BAND = "0.8"; MED = "black"
fig, ax = plt.subplots(2, 3, figsize=(24 * CM, 14 * CM), constrained_layout=True)
for ci, s in enumerate(SIMS):
    d = DAT[s]
    # row 1: full range
    a = ax[0, ci]
    x0, x1 = d["llp"].min(), max(d["best"], d["rmax"])
    a.hist(d["llp"], bins=np.linspace(x0, x1, 60), color=BAR)
    a.axvspan(d["rmin"], d["rmax"], color=BAND, zorder=0)
    a.axvline(d["rmed"], color=MED, lw=1.2, zorder=4)
    a.set_xlim(x0, x1 + (x1 - x0) * 0.01); a.set_title(f"synthetic dataset {s}", fontsize=9)
    # row 2: zoom to upper tail
    b = ax[1, ci]
    zl, zr = d["p99"], d["rmax"] + (d["rmax"] - d["p99"]) * 0.06
    b.hist(d["llp"], bins=np.linspace(zl, zr, 45), color=BAR)
    b.axvspan(d["rmin"], d["rmax"], color=BAND, zorder=0)
    b.axvline(d["rmed"], color=MED, lw=1.2, zorder=4)
    b.set_xlim(zl, zr)
    b.text(0.03, 0.94, "(zoomed in)", transform=b.transAxes, ha="left", va="top", fontsize=8, style="italic")
    pt = "point" if d["n_in_band"] == 1 else "points"
    note = f"{d['n_in_band']} design {pt} in reference band"
    if s == 74: note += f"\ngap best design → worst reference draw = {abs(d['gap']):.1f} nats"
    b.text(0.97, 0.94, note, transform=b.transAxes, ha="right", va="top", fontsize=7)
for a in ax.ravel():
    a.grid(axis="y", color="0.9", lw=0.6); a.set_axisbelow(True); a.tick_params(labelsize=6.5)
    a.set_xlabel("true log likelihood (nats)", fontsize=7.5)
fig.supylabel("number of design points", fontsize=9)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_design_coverage.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
plt.close(fig)

# plotdata CSV
pd.DataFrame([dict(dataset=s, ref_ll_min=DAT[s]["rmin"], ref_ll_median=DAT[s]["rmed"], ref_ll_max=DAT[s]["rmax"],
                   design_ll_min=DAT[s]["llp"].min(), design_ll_median=float(np.median(DAT[s]["llp"])),
                   design_ll_p99=DAT[s]["p99"], design_ll_best=DAT[s]["best"],
                   n_design_in_ref_band=DAT[s]["n_in_band"], gap_best_to_worstref_nats=DAT[s]["gap"])
              for s in SIMS]).to_csv(f"{OUT}/fig_design_coverage_plotdata.csv", index=False)

# table
rows = []
for s in SIMS:
    d = DAT[s]
    rows.append(dict(dataset=s, hpd_5th=d["a5"], hpd_50th=d["a50"], in_all_31_CIs=d["b"],
                     median_CIs_inside=d["bmed"], in_95_ellipsoid=d["c"],
                     nn_ref_to_design_SD=round(d["nn_d"], 2), nn_among_ref_SD=round(d["nn_r"], 2),
                     log10_vol_ratio=round(d["log10_ratio"], 1),
                     uniform_design_size=f"1e{-d['log10_ratio']:.1f}"))
tab = pd.DataFrame(rows); tab.to_csv(f"{OUT}/design_coverage_table.csv", index=False)
md = ["| dataset | HPD ≥5th | HPD ≥50th | in all 31 CIs | median CIs inside | in 95% ellipsoid | NN ref→design (SD) | NN among ref (SD) | log₁₀(V_post/V_box) | uniform design size |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['dataset']} | {r['hpd_5th']}/10000 | {r['hpd_50th']}/10000 | {r['in_all_31_CIs']}/10000 | "
              f"{r['median_CIs_inside']}/31 | {r['in_95_ellipsoid']}/10000 | {r['nn_ref_to_design_SD']} | "
              f"{r['nn_among_ref_SD']} | {r['log10_vol_ratio']} | ~10^{-r['log10_vol_ratio']:.1f} |")
print("\n".join(md))
print(f"\nwrote {OUT}/fig_design_coverage.{{pdf,png}} + _plotdata.csv + design_coverage_table.csv")
