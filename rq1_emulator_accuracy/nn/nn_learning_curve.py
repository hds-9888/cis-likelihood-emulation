"""NN ensemble learning-curve sweep (tuned-similar and diversified) on the same
per-(sim, size, rep) LHS designs as the GP kernel-LC sweep, so the NN and GP curves are
directly comparable.

each design is regenerated bit-identically to the GP path (verified by verify_nn_lc_designs.py)
rather than reloaded, and each cell records external LHS-NRMSE and an argmax phantom-peak
screen using the exact GP-sweep recipe, with the ensemble-mean prediction in place of the GP
mean. rows share the GP sweep's schema plus a 'model' column so GP and NN results concatenate
for shared plotting. read-only on the imported training modules.

CLI: nn_learning_curve.py --sim S [--sizes 500 1000 5000 10000]
                         [--rep-offsets 1 2 3 4 5]
                         [--models nn_tuned nn_diversified]
                         [--epochs 300] [--mlp-n-iter 30] [--search-epochs 30]
                         [--n-lhs-test 1000]
                         [--smoke] [--require-cuda]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import warnings
from typing import Dict, List, Tuple

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import scipy.optimize
import torch
from joblib import Parallel, delayed
from scipy.stats import qmc

from config import *  # PROBABILISTIC_model_CLASS, model, PRIORS, N_DAYS, N_strata

import _nn_ensemble_common as C
import _nn_ensemble_tuned as TUNED
import _nn_ensemble_diversified as DIV


ALLOWED_SIMS = (74, 58, 2)
N_TRAIN_TARGET = 10_000   # the split-seed constant from _kernel_lc_sim74:181
OUT_DIR = "results/nn_learning_curve"

# argmax screen (verbatim from _kernel_lc_sim74.py:64-67)
N_SOBOL_SEED = 5000
N_REFINE_TOP = 10
LBFGS_MAXITER = 30
SOBOL_SEED = 0

# external LHS-NRMSE test set seed (verbatim from _kernel_lc_sim74.py:353)
EXT_TEST_SEED = 99_999_999


# sim + simulator object setup
def setup_sim(sim: int):
    data = pd.read_csv("data/sim_output.csv", dtype={"age": "string"},
                       parse_dates=["date"], index_col=0)
    d = data[data["sim"] == sim]
    NUM_TESTED = d["num_tests"].values.reshape((N_DAYS, N_STRATA))
    NUM_POSITIVE = d["obs_positives"].values.reshape((N_DAYS, N_STRATA))
    lp = PROBABILISTIC_MODEL_CLASS(model, NUM_POSITIVE, NUM_TESTED, PRIORS)
    return lp


def call_logposterior(lp, theta):
    try:
        return float(np.atleast_1d(lp(theta)).flatten()[0])
    except Exception:
        return float("nan")


def call_logprior(lp, theta):
    return float(np.atleast_1d(lp.param_array_to_dict(theta)[0])[0])


def parallel_logposterior(lp, X):
    return np.asarray(Parallel(n_jobs=-1)(
        delayed(call_logposterior)(lp, t) for t in X))


def parallel_logprior(lp, X):
    return np.asarray(Parallel(n_jobs=-1)(
        delayed(call_logprior)(lp, t) for t in X))


# bounds — verbatim from _kernel_lc_sim74.py:127-135. cached once per sim.
_bounds_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
def lhs_bounds(sim: int):
    if sim in _bounds_cache:
        return _bounds_cache[sim]
    lp = setup_sim(sim)
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(10_000):
        d = {k: v.draw_from_prior(random_state=rng) for k, v in PRIORS.items()}
        samples.append(lp.param_value_dict_to_array(d))
    calib = np.array(samples)
    lo = np.percentile(calib, 0.5, axis=0)
    hi = np.percentile(calib, 99.5, axis=0)
    _bounds_cache[sim] = (lo, hi)
    return lo, hi


# per-cell design + targets — verbatim seed + scale + non-finite drop
def lhs_seed(sim: int, n_train: int, rep_offset: int) -> int:
    return sim * 1_000_000 + n_train + rep_offset


def generate_design(sim: int, n_train: int, rep_offset: int, lo, hi):
    seed = lhs_seed(sim, n_train, rep_offset)
    sampler = qmc.LatinHypercube(d=C.N_PARAMS, seed=seed)
    X = qmc.scale(sampler.random(n=n_train), lo, hi).astype(np.float32)
    return X, seed


def design_with_y(lp, sim: int, n_train: int, rep_offset: int, lo, hi):
    X, seed = generate_design(sim, n_train, rep_offset, lo, hi)
    y_logpost = parallel_logposterior(lp, X)
    finite = np.isfinite(y_logpost)
    if finite.sum() < len(X):
        X = X[finite]
        y_logpost = y_logpost[finite]
    y_logprior = parallel_logprior(lp, X)
    y_loglik = (y_logpost - y_logprior).astype(np.float32)
    return X, y_loglik, seed


# in-design split — matches _kernel_lc_sim74.py:180-184 (np.random.RandomState
# with seed SIM*100 + N_TRAIN_target; not default_rng).
def in_design_split(n_pool: int, sim: int):
    rng = np.random.RandomState(sim * 100 + N_TRAIN_TARGET)
    perm = rng.permutation(n_pool)
    n_val = int(n_pool * 0.1)
    idx_val = perm[:n_val]
    idx_tr = perm[n_val:]
    return idx_tr, idx_val


# ensemble training paths — reuse imported routines from the shared modules.
# neither path is redefined here; we just orchestrate them per cell.
def train_nn_tuned(X_tr_std, y_tr_std, X_val_std, y_val_raw, stats,
                   sim: int, n_train: int, rep_offset: int,
                   mlp_n_iter: int, search_epochs: int, final_epochs: int,
                   device: torch.device):
    """random search (TUNED.sample_config, TUNED.train_mlp, TUNED.predict_raw,
    TUNED.nrmse_raw) on the 90/10 fold, then 5 members at the chosen config
    with seeds 3000-3004."""
    # per-cell search RNG — derived from the cell coordinates so different
    # cells have different searches (matches _nn_ensemble_tuned.py:226 pattern).
    rng = np.random.default_rng(C.split_seed(sim, n_train) + 1000 + rep_offset)
    best_val = float("inf")
    best_cfg: Dict = {}
    for i in range(mlp_n_iter):
        cfg = TUNED.sample_config(rng)
        cand_seed = int(C.split_seed(sim, n_train) + 100_000 + 1000 * rep_offset + i)
        net = TUNED.train_mlp(
            X_tr_std, y_tr_std,
            hidden_layers=cfg["hidden_layers"], lr=cfg["lr"],
            dropout=cfg["dropout"], weight_decay=cfg["weight_decay"],
            n_epochs=search_epochs, seed=cand_seed, device=device,
        )
        y_val_pred = TUNED.predict_raw(net, X_val_std, stats, device)
        v = TUNED.nrmse_raw(y_val_raw, y_val_pred)
        if v < best_val:
            best_val = float(v)
            best_cfg = dict(cfg)

    members: List[torch.nn.Module] = []
    for s in TUNED.FULL_MEMBER_SEEDS:
        net = TUNED.train_mlp(
            X_tr_std, y_tr_std,
            hidden_layers=best_cfg["hidden_layers"], lr=best_cfg["lr"],
            dropout=best_cfg["dropout"], weight_decay=best_cfg["weight_decay"],
            n_epochs=final_epochs, seed=int(s), device=device,
        )
        members.append(net)
    return members, dict(
        hidden_layers=list(best_cfg["hidden_layers"]),
        lr=float(best_cfg["lr"]),
        weight_decay=float(best_cfg["weight_decay"]),
        dropout=float(best_cfg["dropout"]),
        search_val_nrmse=float(best_val),
    )


def train_nn_diversified(X_tr_std, y_tr_std, X_val_std, y_val_raw, stats,
                         epochs: int, device: torch.device):
    """run DIV.train_member over the verbatim members_full table."""
    members: List[torch.nn.Module] = []
    per_member = []
    for k, h, wd, seed in DIV.MEMBERS_FULL:
        net, uf, vn, tt = DIV.train_member(
            k=k, hidden_layers=h, wd=wd, init_seed=seed,
            X_tr_std=X_tr_std, y_tr_std=y_tr_std,
            X_val_std=X_val_std, y_val_raw=y_val_raw,
            stats=stats, n_epochs=epochs, device=device,
        )
        members.append(net)
        per_member.append(dict(id=k, hidden_layers=list(h),
                                weight_decay=float(wd),
                                init_seed=int(seed),
                                unique_bootstrap_frac=float(uf),
                                val_nrmse=float(vn),
                                train_time_s=float(tt)))
    return members, dict(members=per_member)


# ensemble inference utilities (reused for ext NRMSE, B&O, argmax)
def ensemble_predict_raw(members, X_raw, stats, device):
    """return (mean_raw, std_raw) on raw log-lik scale across members."""
    Xn = C.standardise_apply(X_raw, stats)
    Xt = torch.tensor(Xn, dtype=torch.float32, device=device)
    with torch.no_grad():
        preds_std = torch.stack([m(Xt) for m in members], dim=0).cpu().numpy()
    preds_raw = preds_std * float(stats["y_std"]) + float(stats["y_mean"])
    return preds_raw.mean(axis=0), preds_raw.std(axis=0, ddof=1)


def ensemble_mean_only(members, X_raw, stats, device):
    return ensemble_predict_raw(members, X_raw, stats, device)[0]


def nrmse_local(y_true_raw, y_pred_raw):
    """local within-set normaliser — matches GP sweep at _kernel_lc_sim74:232."""
    rng = float(y_true_raw.max() - y_true_raw.min())
    if rng <= 0.0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true_raw - y_pred_raw) ** 2)) / rng)


# argmax phantom-peak screen — verbatim from _kernel_lc_sim74.py:292-336 with
# the GP's predict_mean_only replaced by ensemble_mean_only.
def argmax_screen(members, lp, lo, hi, stats, device):
    sob = qmc.Sobol(d=C.N_PARAMS, scramble=True, seed=SOBOL_SEED)
    Xc = qmc.scale(sob.random(n=N_SOBOL_SEED), lo, hi).astype(np.float64)
    mu_loglik = ensemble_mean_only(members, Xc.astype(np.float32), stats, device)
    lpr = parallel_logprior(lp, Xc)
    mu_logpost = mu_loglik + lpr
    top_idx = np.argsort(-mu_logpost)[:N_REFINE_TOP]

    def neg_mu(x):
        x = np.clip(x, lo, hi)
        m = float(ensemble_mean_only(members, x.reshape(1, -1).astype(np.float32),
                                      stats, device)[0])
        return -(m + call_logprior(lp, x))

    best_x = None
    best_mu = -np.inf
    n_fail = 0
    for j in top_idx:
        try:
            res = scipy.optimize.minimize(
                neg_mu, Xc[j].copy(), method="L-BFGS-B",
                bounds=list(zip(lo, hi)),
                options={"maxiter": LBFGS_MAXITER, "disp": False})
            if -res.fun > best_mu:
                best_mu = float(-res.fun)
                best_x = res.x
        except Exception:
            n_fail += 1

    if best_x is None:
        j_best = int(np.argmax(mu_logpost))
        best_x = Xc[j_best]
        best_mu = float(mu_logpost[j_best])
    best_x = np.clip(best_x, lo, hi)
    pred_loglik = float(ensemble_mean_only(members, best_x.reshape(1, -1).astype(np.float32),
                                            stats, device)[0])
    pred_logprior = call_logprior(lp, best_x)
    pred_logpost = pred_loglik + pred_logprior
    # Ensemble's own spread at the argmax (in raw log-lik units)
    _, spread = ensemble_predict_raw(members, best_x.reshape(1, -1).astype(np.float32),
                                      stats, device)
    sigma_at_argmax = float(spread[0])
    true_logpost = call_logposterior(lp, best_x)
    gap = pred_logpost - true_logpost
    D_argmax = (true_logpost - pred_logpost) / max(sigma_at_argmax, 1e-9)
    return dict(
        pred_logpost=float(pred_logpost),
        true_logpost=float(true_logpost),
        sigma_at_argmax=sigma_at_argmax,
        D_argmax=float(D_argmax),
        gap=float(gap),
        n_refine_failed=int(n_fail),
    )


# sets A/B at the trained ensemble — optional but cheap; mirrors GP sweep cols.
# (A_*/B_* columns kept blank if the per-sim CSVs are missing — diagnostic only.)
def bo_at_set(members, X_set_raw, y_logpost_set, logprior_set, stats, device):
    mean_loglik, spread = ensemble_predict_raw(members, X_set_raw.astype(np.float32),
                                                stats, device)
    mu_logpost = mean_loglik + logprior_set
    residual = y_logpost_set - mu_logpost
    sigma = np.clip(spread, 1e-30, None)
    D = residual / sigma
    return dict(
        mean_D=float(D.mean()),
        sd_D=float(D.std(ddof=1)),
        frac_abs_D_gt2=float(np.mean(np.abs(D) > 2)),
        sigma_mean=float(sigma.mean()),
    )


# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, required=True,
                    help="One of {74, 58, 2}.")
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[500, 1000, 5000, 10000])
    ap.add_argument("--rep-offsets", type=int, nargs="+",
                    default=[1, 2, 3, 4, 5])
    ap.add_argument("--models", nargs="+",
                    default=["nn_tuned", "nn_diversified"],
                    choices=["nn_tuned", "nn_diversified"])
    ap.add_argument("--epochs", type=int, default=300,
                    help="Final-fit epoch budget (matches diversified default).")
    ap.add_argument("--mlp-n-iter", type=int, default=30,
                    help="Tuned-similar search budget per cell.")
    ap.add_argument("--search-epochs", type=int, default=30,
                    help="Epochs per tuned-similar candidate.")
    ap.add_argument("--n-lhs-test", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny: 1 size=500, 1 rep, 2 candidates, 3/5 epochs, 2 members.")
    ap.add_argument("--require-cuda", action="store_true",
                    help="Fail fast if no GPU (use in Slurm).")
    args = ap.parse_args()

    if args.sim not in ALLOWED_SIMS:
        raise SystemExit(f"--sim must be one of {ALLOWED_SIMS}; got {args.sim}")

    cuda_ok = torch.cuda.is_available()
    if args.require_cuda and not cuda_ok:
        sys.stderr.write("FATAL: --require-cuda set but no CUDA. Exiting.\n")
        sys.exit(1)
    device = torch.device("cuda" if cuda_ok else "cpu")

    if args.smoke:
        sizes = [500]
        rep_offsets = [1]
        epochs = 5
        mlp_n_iter = 2
        search_epochs = 3
        n_lhs_test = 64
    else:
        sizes = args.sizes
        rep_offsets = args.rep_offsets
        epochs = args.epochs
        mlp_n_iter = args.mlp_n_iter
        search_epochs = args.search_epochs
        n_lhs_test = args.n_lhs_test

    print(f"=== NN learning-curve sweep  sim={args.sim}  device={device}  smoke={args.smoke} ===")
    print(f"  models={args.models}  sizes={sizes}  reps={rep_offsets}")
    print(f"  budgets: epochs={epochs}  mlp_n_iter={mlp_n_iter}  search_epochs={search_epochs}")
    print(f"  cuda_available={cuda_ok}  require_cuda={args.require_cuda}")

    lp = setup_sim(args.sim)
    lo, hi = lhs_bounds(args.sim)
    print(f"  bounds estimated from 10k prior draws (default_rng(42))")

    # external test set — built once.
    print(f"\nBuilding external test set (N={n_lhs_test}, seed={EXT_TEST_SEED})...")
    ext_sampler = qmc.LatinHypercube(d=C.N_PARAMS, seed=EXT_TEST_SEED)
    X_ext = qmc.scale(ext_sampler.random(n=n_lhs_test), lo, hi).astype(np.float64)
    # sha-gate (comparability): at the certified N=1000, assert this external prior-box
    # test design is bit-identical to the one the GP recompute + gp_sigma_exact_full.py
    # score on (EXPECTED_first_ROW_SHA = 4f6a7604ff42245b). this guards against a silent
    # LHS-bounds drift that would put NN and GP NRMSE on different test sets. the NRMSE
    # denominator is unchanged — the within-set range of this same set, exactly as the GP
    # recompute uses (gp_priorbox_recompute.py:248), so NN and GP stay on one axis.
    # skipped for other N (e.g. --smoke n=64): the LHS first row is N-specific.
    if n_lhs_test == 1000:
        _sha = hashlib.sha256(X_ext[0].tobytes()).hexdigest()[:16]
        if _sha != "4f6a7604ff42245b":
            raise SystemExit(
                f"FATAL: external test design sha mismatch — expected 4f6a7604ff42245b, "
                f"got {_sha}. NN would not be scoring on the GP's prior-box test set; aborting.")
        print(f"  sha-gate OK: test design first-row sha256[:16] = {_sha} "
              f"(matches GP recompute / gp_sigma_exact_full)")
    y_ext_logpost = parallel_logposterior(lp, X_ext)
    fmask = np.isfinite(y_ext_logpost)
    X_ext = X_ext[fmask]
    y_ext_logpost = y_ext_logpost[fmask]
    y_ext_logprior = parallel_logprior(lp, X_ext)
    y_ext_loglik = (y_ext_logpost - y_ext_logprior).astype(np.float32)
    print(f"  ext test: N={len(X_ext)} finite  log-lik range "
          f"[{y_ext_loglik.min():.0f}, {y_ext_loglik.max():.0f}]")

    # optional sets A/B (informational, blank if missing)
    setA = setB = None
    try:
        dfA = pd.read_csv(f"data/setA_sim{args.sim}.csv")
        dfB = pd.read_csv(f"data/setB_sim{args.sim}.csv")
        PARAM_NAMES = lp.get_param_names()
        setA = (dfA[PARAM_NAMES].values.astype(np.float64),
                dfA["true_logpost"].values.astype(np.float64),
                dfA["true_logprior"].values.astype(np.float64))
        setB = (dfB[PARAM_NAMES].values.astype(np.float64),
                dfB["true_logpost"].values.astype(np.float64),
                dfB["true_logprior"].values.astype(np.float64))
        print(f"  set A: N={len(dfA)}   set B: N={len(dfB)}")
    except FileNotFoundError:
        print("  set A/B CSVs not present — A_*/B_* columns will be NaN")

    rows_bo: List[Dict] = []
    rows_arg: List[Dict] = []

    for n in sizes:
        print(f"\n=== size n={n} ===")
        for rep in rep_offsets:
            print(f"\n  -- design rep={rep} --")
            t0 = time.perf_counter()
            X_pool, y_loglik, seed = design_with_y(lp, args.sim, n, rep, lo, hi)
            print(f"    X{X_pool.shape}  y{y_loglik.shape}  seed={seed}  "
                  f"sim {time.perf_counter()-t0:.1f}s")

            # in-design 90/10 split — matches GP cell exactly.
            idx_tr, idx_val = in_design_split(len(X_pool), args.sim)
            X_tr = X_pool[idx_tr]; X_val = X_pool[idx_val]
            y_tr = y_loglik[idx_tr]; y_val = y_loglik[idx_val]
            stats = C.standardise_fit(X_tr, y_tr)
            X_tr_std = C.standardise_apply(X_tr, stats)
            X_val_std = C.standardise_apply(X_val, stats)
            y_tr_std = ((y_tr - float(stats["y_mean"])) / float(stats["y_std"])).astype(np.float32)
            y_val_raw = y_val

            for mname in args.models:
                t1 = time.perf_counter()
                if mname == "nn_tuned":
                    members, meta = train_nn_tuned(
                        X_tr_std, y_tr_std, X_val_std, y_val_raw, stats,
                        args.sim, n, rep,
                        mlp_n_iter, search_epochs, epochs, device)
                elif mname == "nn_diversified":
                    members, meta = train_nn_diversified(
                        X_tr_std, y_tr_std, X_val_std, y_val_raw, stats,
                        epochs, device)
                else:
                    raise ValueError(mname)
                train_time = float(time.perf_counter() - t1)

                # in-design val NRMSE (ensemble mean, local normaliser on val fold)
                y_val_pred = ensemble_mean_only(members, X_val, stats, device)
                in_design_nrmse = nrmse_local(y_val_raw, y_val_pred)

                # external NRMSE — local normaliser on the ext test set.
                # fix 1 (reporting only): use ensemble_predict_raw to also obtain the
                # per-point member std (ddof=1, 1/(M-1)). ensemble_mean_only is defined
                # as ensemble_predict_raw(...)[0], so y_ext_pred — and therefore
                # ext_nrmse below — are byte-for-byte identical to before; only the
                # ext_sigma_* summaries are new. the scored NRMSE, the test set, and the
                # sha-gated design are untouched.
                y_ext_pred, y_ext_sigma = ensemble_predict_raw(members, X_ext, stats, device)
                ext_nrmse = nrmse_local(y_ext_loglik, y_ext_pred)
                ext_sigma_mean = float(np.mean(y_ext_sigma))
                ext_sigma_median = float(np.median(y_ext_sigma))
                # fix 2 (reporting only): record the exact denominator nrmse_local used
                # — the within-set range of the float32 ext-test loglik — so GP-vs-NN
                # bit-identity is readable from disk. same array + ops as nrmse_local's
                # internal `rng`, hence the identical value.
                ext_nrmse_denom = float(y_ext_loglik.max() - y_ext_loglik.min())

                # sets A/B (optional)
                d_A = (bo_at_set(members, setA[0], setA[1], setA[2], stats, device)
                       if setA is not None else
                       dict(mean_D=float("nan"), sd_D=float("nan"),
                            frac_abs_D_gt2=float("nan"), sigma_mean=float("nan")))
                d_B = (bo_at_set(members, setB[0], setB[1], setB[2], stats, device)
                       if setB is not None else
                       dict(mean_D=float("nan"), sd_D=float("nan"),
                            frac_abs_D_gt2=float("nan"), sigma_mean=float("nan")))

                # argmax phantom-peak screen
                t2 = time.perf_counter()
                am = argmax_screen(members, lp, lo, hi, stats, device)
                argmax_time = float(time.perf_counter() - t2)
                print(f"    {mname}: train {train_time:.1f}s  "
                      f"in_NRMSE={in_design_nrmse:.4f}  ext_NRMSE={ext_nrmse:.4f}  "
                      f"gap={am['gap']:+.0f}  D={am['D_argmax']:+.2f}  argmax_t={argmax_time:.1f}s")

                rows_bo.append(dict(
                    model=mname,
                    sim=args.sim, n_train=n, rep_offset=rep, lhs_seed=seed,
                    train_time_s=train_time,
                    in_design_val_nrmse_lhs=in_design_nrmse,
                    ext_val_nrmse_lhs=ext_nrmse,
                    ext_sigma_mean=ext_sigma_mean,
                    ext_sigma_median=ext_sigma_median,
                    ext_nrmse_denom=ext_nrmse_denom,
                    A_mean_D=d_A["mean_D"], A_sd_D=d_A["sd_D"],
                    A_sigma_mean=d_A["sigma_mean"],
                    B_mean_D=d_B["mean_D"], B_sd_D=d_B["sd_D"],
                    B_frac_abs_D_gt2=d_B["frac_abs_D_gt2"],
                    B_sigma_mean=d_B["sigma_mean"],
                ))
                rows_arg.append(dict(
                    model=mname,
                    sim=args.sim, n_train=n, rep_offset=rep, lhs_seed=seed,
                    train_time_s=train_time, argmax_time_s=argmax_time,
                    pred_logpost=am["pred_logpost"],
                    true_logpost=am["true_logpost"],
                    sigma_at_argmax=am["sigma_at_argmax"],
                    D_argmax=am["D_argmax"], gap=am["gap"],
                    n_refine_failed=am["n_refine_failed"],
                ))

    os.makedirs(OUT_DIR, exist_ok=True)
    df_bo = pd.DataFrame(rows_bo)
    df_arg = pd.DataFrame(rows_arg)
    bo_path = f"{OUT_DIR}/raw_sim{args.sim}.csv"
    ar_path = f"{OUT_DIR}/argmax_raw_sim{args.sim}.csv"
    df_bo.to_csv(bo_path, index=False)
    df_arg.to_csv(ar_path, index=False)
    print(f"\nSaved {bo_path}  ({len(df_bo)} rows)")
    print(f"Saved {ar_path}  ({len(df_arg)} rows)")


if __name__ == "__main__":
    main()
