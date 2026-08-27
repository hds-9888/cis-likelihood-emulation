"""stage 4 diagnostics + comparison: retrained-300ep vs ES-3000ep emulator MCMC.

for each dataset (sim74 rep2, sim58 rep3, sim2 rep4) and each ensemble (retrained,
ES) computes, from the 4 post-burn chains:
  * R-hat (31 params), bulk & tail ESS               (arviz, full post-burn)
  * n_chains reaching convergence                     (per-chain split-R-hat < 1.01)
  * # of 31 params whose 95% CI overlaps the reference posterior's
  * KL vs reference posterior (moment-matched multivariate Gaussian, NATS -
    same unit as the chapter-4 KL table; labelled distinctly from the Bevins
    emulator-error KL)
  * whether any chain reached a positive emulator log-likelihood (decimated eval)

writes per-run JSON + results/nn_es3000/mcmc_comparison.csv. read-only w.r.t chains.
"""
import os, sys, json, glob
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, arviz as az

from config import *
import _s3_emulator_wrappers as W
from _s2_josh_reference import load_josh_reference

BURN = 500_000
SCRATCH = "results/stage3_emulator_mcmc/ref_cache"
ES_FULL = "results/nn_es3000/stage3_emulator_mcmc/full"
RET_FULL = "results/stage3_emulator_mcmc/full"
ES_MODELS = "results/nn_es3000/stage3_emulator_mcmc/models"
RET_MODELS = "results/stage3_emulator_mcmc/models"
SPECS = [(74, 2), (58, 3), (2, 4)]   # (sim, rep)
OUT = "results/nn_es3000"


def load_chains(full_dir, tag):
    return [np.load(f"{full_dir}/{tag}/chain{c}_full.npy") for c in range(4)]


def gaussian_kl(mcmc, ref):
    """KL( N(mean,cov)_mcmc || N(mean,cov)_ref ) in nats, moment-matched, 31-dim."""
    m1, m0 = mcmc.mean(0), ref.mean(0)
    S1 = np.cov(mcmc, rowvar=False); S0 = np.cov(ref, rowvar=False)
    k = m1.shape[0]
    S0i = np.linalg.pinv(S0)
    _, ld1 = np.linalg.slogdet(S1); _, ld0 = np.linalg.slogdet(S0)
    diff = m0 - m1
    return float(0.5 * (np.trace(S0i @ S1) + diff @ S0i @ diff - k + (ld0 - ld1)))


def ci_overlap(mcmc, ref, lo=2.5, hi=97.5):
    n = 0
    for p in range(mcmc.shape[1]):
        a1, b1 = np.percentile(mcmc[:, p], [lo, hi])
        a0, b0 = np.percentile(ref[:, p], [lo, hi])
        if not (b1 < a0 or a1 > b0):
            n += 1
    return n


def per_chain_converged(chains_pb):
    """count chains whose single-chain split-R-hat (<1.01 all params) indicates convergence."""
    n = 0
    for ch in chains_pb:
        half = ch.shape[0] // 2
        split = np.stack([ch[:half], ch[half:2 * half]], 0)          # (2, half, 31)
        idata = az.from_dict(posterior={f"p{p}": split[:, :, p] for p in range(31)})
        if float(az.rhat(idata).to_array().max()) < 1.01:
            n += 1
    return n


def any_positive_loglik(sim, rep, chains, model_dir, decimate=10):
    loglik, _ = W.build_nn_wrapper(sim, rep, model_dir=model_dir)
    per_chain = []
    for ch in chains:
        sub = ch[::decimate]
        mx = max(float(loglik(sub[i])) for i in range(len(sub)))
        per_chain.append(mx)
    return per_chain            # max emulator loglik per chain (decimated)


def process(kind, sim, rep, full_dir, model_dir, ref):
    tag = f"nn_nn_tuned_sim{sim}_rep{rep}"
    chains = load_chains(full_dir, tag)
    pb = [c[BURN:] for c in chains]                                  # 4 x 500000 x 31
    stack = np.stack(pb, 0).astype(np.float64)                      # (4, 500000, 31)
    idata = az.from_dict(posterior={f"p{p}": stack[:, :, p] for p in range(31)})
    summ = az.summary(idata, round_to=None)
    pooled = stack.reshape(-1, 31)

    maxll = any_positive_loglik(sim, rep, chains, model_dir)
    n_pos = int(sum(1 for m in maxll if m > 0.0))

    row = dict(kind=kind, sim=sim, rep=rep, n_chains=4,
               max_rhat=float(summ.r_hat.max()), mean_rhat=float(summ.r_hat.mean()),
               min_ess_bulk=float(summ.ess_bulk.min()), min_ess_tail=float(summ.ess_tail.min()),
               mean_ess_bulk=float(summ.ess_bulk.mean()),
               n_chains_converged=per_chain_converged(pb),
               converged_overall=bool(summ.r_hat.max() < 1.01 and summ.ess_bulk.min() > 400
                                      and summ.ess_tail.min() > 400),
               ci_overlap_31=ci_overlap(pooled, ref),
               kl_vs_ref_gauss_nats=gaussian_kl(pooled, ref),
               n_chains_positive_loglik=n_pos,
               max_loglik_per_chain=[round(m, 2) for m in maxll])
    json.dump(row, open(f"{OUT}/diag_{kind}_sim{sim}_rep{rep}.json", "w"), indent=2, default=float)
    print(f"  [{kind}] sim{sim} rep{rep}: max_rhat={row['max_rhat']:.3f} "
          f"min_ess_bulk={row['min_ess_bulk']:.0f} CIoverlap={row['ci_overlap_31']}/31 "
          f"KLref={row['kl_vs_ref_gauss_nats']:.1f} nats pos_loglik_chains={n_pos}/4", flush=True)
    return row


def main():
    rows = []
    for sim, rep in SPECS:
        ref = np.asarray(load_josh_reference(sim, SCRATCH, verbose=False)["X"], np.float64)
        rows.append(process("retrained_300ep", sim, rep, RET_FULL, RET_MODELS, ref))
        rows.append(process("es_3000ep", sim, rep, ES_FULL, ES_MODELS, ref))

    # side-by-side comparison
    comp = []
    for sim, rep in SPECS:
        r = next(x for x in rows if x["kind"] == "retrained_300ep" and x["sim"] == sim)
        e = next(x for x in rows if x["kind"] == "es_3000ep" and x["sim"] == sim)
        comp.append(dict(sim=sim, rep=rep,
                         n_chains_converged_retrained=r["n_chains_converged"], n_chains_converged_es=e["n_chains_converged"],
                         max_rhat_retrained=r["max_rhat"], max_rhat_es=e["max_rhat"],
                         min_ess_bulk_retrained=r["min_ess_bulk"], min_ess_bulk_es=e["min_ess_bulk"],
                         ci_overlap_retrained=r["ci_overlap_31"], ci_overlap_es=e["ci_overlap_31"],
                         kl_vs_ref_nats_retrained=r["kl_vs_ref_gauss_nats"], kl_vs_ref_nats_es=e["kl_vs_ref_gauss_nats"],
                         pos_loglik_chains_retrained=r["n_chains_positive_loglik"], pos_loglik_chains_es=e["n_chains_positive_loglik"]))
    df = pd.DataFrame(comp)
    df.to_csv(f"{OUT}/mcmc_comparison.csv", index=False)
    print(f"\nwrote {OUT}/mcmc_comparison.csv ({len(df)} datasets)")
    tot_ret = sum(c["pos_loglik_chains_retrained"] for c in comp)
    tot_es = sum(c["pos_loglik_chains_es"] for c in comp)
    print(f"positive-loglik chains: retrained {tot_ret}/12,  ES {tot_es}/12", flush=True)


if __name__ == "__main__":
    main()
