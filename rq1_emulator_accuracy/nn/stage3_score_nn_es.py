"""stage 3: re-score the 3000-epoch ES ensembles (models/nn_es3000/) by the same code paths as
the originals, writing into results/nn_es3000/ — fig 4.1 ext-LHS prior NRMSE, fig 4.2
posterior error, and the Bevins KL, each computed exactly as in the originals.

the only simulator calls are the external-LHS test targets (1,000 points/sim, computed once
and cached): a fixed evaluation reference, not training or inference targets, from the same
parallel_logposterior path as the stage-1 GP rescore. fig 4.2 and the KL use only cached
posterior draws. incremental writes with resume-skip; writes only into results/nn_es3000/.
"""
import os, sys, glob, hashlib
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import numpy as np, pandas as pd, torch
from scipy.stats import qmc

import nn_learning_curve as NLC
import _nn_ensemble_common as C
import posterior_chi2_table as P
import _s2_bevins_kl as K

MODELS = "models/nn_es3000"
OUT = "results/nn_es3000"
POSTDIR = "results/stage2_posterior"
SIMS = [74, 58, 2]
SIZES = [500, 1000, 5000, 10000]
REPS = [1, 2, 3, 4, 5]
TYPES = ["tuned", "div"]
TYPE2CURVE = {"tuned": "nn_tuned", "div": "nn_diversified"}
N_EXT = 1000
EXT_SHA = "4f6a7604ff42245b"
DEV = torch.device("cpu")


def ext_targets(sim):
    """cached ext-LHS test set + targets. simulator (once/sim). same set as GP prior-box."""
    cache = f"{OUT}/ext_targets_sim{sim}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return z["X"].astype(np.float64), z["y"].astype(np.float64), float(z["denom"])
    lp = NLC.setup_sim(sim)
    lo, hi = NLC.lhs_bounds(sim)
    X = qmc.scale(qmc.LatinHypercube(d=C.N_PARAMS, seed=NLC.EXT_TEST_SEED).random(n=N_EXT),
                  lo, hi).astype(np.float64)
    assert hashlib.sha256(X[0].tobytes()).hexdigest()[:16] == EXT_SHA, f"sim{sim} ext sha-gate FAILED"
    y_lp = NLC.parallel_logposterior(lp, X)
    m = np.isfinite(y_lp); Xf = X[m]
    y = (y_lp[m] - NLC.parallel_logprior(lp, Xf)).astype(np.float64)
    denom = float(y.max() - y.min())
    cert = pd.read_csv("results/gp_priorbox/ext_nrmse_denom.csv").set_index("sim").loc[sim, "ext_nrmse_denom"]
    assert abs(denom - float(cert)) / float(cert) < 1e-4, f"sim{sim} ext denom {denom} != certified {cert}"
    os.makedirs(OUT, exist_ok=True)
    np.savez(cache, X=Xf, y=y, denom=denom)
    print(f"  [ext] sim{sim}: N={len(Xf)} denom={denom:.4f} (cert {float(cert):.4f}) -> {cache}", flush=True)
    return Xf, y, denom


def load_ens(typ, sim, n, rep):
    ck = torch.load(f"{MODELS}/ensemble_{typ}_sim{sim}_n{n}_rep{rep}.pt", map_location="cpu", weights_only=False)
    members = C.reconstruct_members(ck, device="cpu")
    stats = C.standardisation_from_checkpoint(ck)
    return members, stats


def append_row(path, row, key_cols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    rows.append(row)
    tmp = path + ".tmp"; pd.DataFrame(rows).to_csv(tmp, index=False); os.replace(tmp, path)


def done_keys(path, key_cols):
    if not os.path.exists(path):
        return set()
    d = pd.read_csv(path)
    return {tuple(r[c] for c in key_cols) for _, r in d.iterrows()}


def main():
    os.makedirs(f"{OUT}/preds", exist_ok=True)
    fig41 = f"{OUT}/fig41_nrmse.csv"
    fig42kl = f"{OUT}/fig42_kl.csv"

    # fig 4.1: ext-LHS NRMSE for all 120 cells
    print("=== Fig 4.1 ext-LHS NRMSE (120 cells) ===", flush=True)
    ext = {s: ext_targets(s) for s in SIMS}
    dk = done_keys(fig41, ["type", "sim", "n_train", "rep"])
    for typ in TYPES:
        for sim in SIMS:
            Xe, ye, denom = ext[sim]
            for n in SIZES:
                for rep in REPS:
                    if (typ, sim, n, rep) in dk:
                        continue
                    members, stats = load_ens(typ, sim, n, rep)
                    pred = NLC.ensemble_predict_raw(members, Xe, stats, DEV)[0]
                    nrmse = float(NLC.nrmse_local(ye, pred))
                    append_row(fig41, dict(type=typ, sim=sim, n_train=n, rep=rep,
                                           ext_nrmse=nrmse, ext_denom=denom, n_ext=len(ye)),
                               ["type", "sim", "n_train", "rep"])
            print(f"  fig4.1 {typ} sim{sim}: done", flush=True)

    # fig 4.2 + KL: n=10000 only, on cached posterior draws
    print("=== Fig 4.2 posterior error + KL (n=10000, 30 cells) ===", flush=True)
    dk2 = done_keys(fig42kl, ["type", "sim", "rep"])
    post = {}
    for sim in SIMS:
        z = np.load(f"{POSTDIR}/test_design_sim{sim}.npz", allow_pickle=False)
        X = np.ascontiguousarray(z["X"], np.float64)
        y = z["log_likelihood"].astype(np.float64)
        assert hashlib.sha256(X[0].tobytes()).hexdigest()[:16] == str(z["test_sha"]), f"sim{sim} posterior sha"
        post[sim] = (X, y)
    for typ in TYPES:
        curve = TYPE2CURVE[typ]
        for sim in SIMS:
            X, y = post[sim]
            for rep in REPS:
                if (typ, sim, rep) in dk2:
                    continue
                members, stats = load_ens(typ, sim, 10000, rep)
                pred = NLC.ensemble_predict_raw(members, X, stats, DEV)[0].astype(np.float64)
                delta = pred - y
                s = P.cell_stats(delta)
                sd_over = float(s["sd_delta"]) / P.POST_DENOM[sim]
                kl = K.kl_from_delta(delta)
                # preds in the same format as stage2_score (fitted_mean_raw NaN for NN)
                pd.DataFrame(dict(point_idx=np.arange(len(y)), target_loglik=y,
                                  pred_loglik=pred, fitted_mean_raw=np.nan)).to_csv(
                    f"{OUT}/preds/nn_{curve}_sim{sim}_rep{rep}.csv", index=False)
                append_row(fig42kl, dict(type=typ, curve=curve, sim=sim, rep=rep,
                                         sd_delta=float(s["sd_delta"]), post_denom=P.POST_DENOM[sim],
                                         sd_delta_over_post_denom=sd_over,
                                         dkl_exact_bits=float(kl["dkl_exact_bits"])),
                           ["type", "sim", "rep"])
            print(f"  fig4.2/KL {typ} sim{sim}: done", flush=True)

    build_comparison()


def build_comparison():
    print("=== assembling comparison.csv ===", flush=True)
    f41 = pd.read_csv(f"{OUT}/fig41_nrmse.csv")
    f42 = pd.read_csv(f"{OUT}/fig42_kl.csv")

    # retrained baselines
    raw = pd.concat([pd.read_csv(f"results/nn_learning_curve/raw_sim{s}.csv").assign(sim=s) for s in SIMS],
                    ignore_index=True)
    chi = pd.read_csv("results/posterior_chi2_table.csv")
    chi = chi[(chi.family == "nn") & (chi.scope == "per_rep")]

    def retrained_kl(curve, sim, rep):
        f = f"{POSTDIR}/preds/nn_{curve}_sim{sim}_rep{rep}.csv"
        d = pd.read_csv(f)
        delta = d["pred_loglik"].to_numpy(np.float64) - d["target_loglik"].to_numpy(np.float64)
        return float(K.kl_from_delta(delta)["dkl_exact_bits"])

    rows = []
    for _, r in f41.iterrows():
        typ, sim, n, rep = r["type"], int(r["sim"]), int(r["n_train"]), int(r["rep"])
        curve = TYPE2CURVE[typ]
        # NRMSE baseline
        b = raw[(raw.model == curve) & (raw.sim == sim) & (raw.n_train == n) & (raw.rep_offset == rep)]
        nr_ret = float(b["ext_val_nrmse_lhs"].iloc[0]) if len(b) else np.nan
        nr_es = float(r["ext_nrmse"])
        row = dict(type=typ, curve=curve, sim=sim, n_train=n, rep=rep,
                   nrmse_retrained_300ep=nr_ret, nrmse_es_3000ep=nr_es,
                   nrmse_ratio=(nr_es / nr_ret if nr_ret else np.nan))
        # posterior + KL only at n=10000
        if n == 10000:
            e = f42[(f42.type == typ) & (f42.sim == sim) & (f42.rep == rep)]
            cb = chi[(chi.curve == curve) & (chi.sim == sim) & (chi.rep.astype(str) == str(rep))]
            po_ret = float(cb["sd_delta_over_post_denom"].iloc[0]) if len(cb) else np.nan
            po_es = float(e["sd_delta_over_post_denom"].iloc[0]) if len(e) else np.nan
            kl_ret = retrained_kl(curve, sim, rep)
            kl_es = float(e["dkl_exact_bits"].iloc[0]) if len(e) else np.nan
            row.update(post_sdOverDenom_retrained_300ep=po_ret, post_sdOverDenom_es_3000ep=po_es,
                       post_ratio=(po_es / po_ret if po_ret else np.nan),
                       kl_bits_retrained_300ep=kl_ret, kl_bits_es_3000ep=kl_es,
                       kl_ratio=(kl_es / kl_ret if kl_ret else np.nan))
        else:
            row.update(post_sdOverDenom_retrained_300ep=np.nan, post_sdOverDenom_es_3000ep=np.nan,
                       post_ratio=np.nan, kl_bits_retrained_300ep=np.nan, kl_bits_es_3000ep=np.nan,
                       kl_ratio=np.nan)
        rows.append(row)
    cols = ["type", "curve", "sim", "n_train", "rep",
            "nrmse_retrained_300ep", "nrmse_es_3000ep", "nrmse_ratio",
            "post_sdOverDenom_retrained_300ep", "post_sdOverDenom_es_3000ep", "post_ratio",
            "kl_bits_retrained_300ep", "kl_bits_es_3000ep", "kl_ratio"]
    df = pd.DataFrame(rows)[cols].sort_values(["type", "sim", "n_train", "rep"]).reset_index(drop=True)
    out = f"{OUT}/comparison.csv"
    tmp = out + ".tmp"; df.to_csv(tmp, index=False); os.replace(tmp, out)
    print(f"wrote {out}: {len(df)} rows ({df['post_ratio'].notna().sum()} with posterior/KL)", flush=True)


if __name__ == "__main__":
    main()
