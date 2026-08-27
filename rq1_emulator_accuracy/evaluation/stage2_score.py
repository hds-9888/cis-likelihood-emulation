"""stage 2: score emulators on the posterior-region test design (the 1,000-point sha-gated
subsample; the gate is asserted before scoring).

per cell: nrmse_post_full_denom (RMSE / full-20k posterior range, fixed per sim — not the
subsample's own range, which shrinks differentially across sims), nrmse_prior_denom (RMSE /
prior-box denominator, so stage 1 and stage 2 share one ruler), and absolute rmse_nats.

GP: loads the n=10000 checkpoints (no retraining), mean only. the mean solve is forced onto
exact Cholesky (max_cholesky_size raised in gpytorch and linear_operator, fast_pred_var off,
asserted per solve) so the CG/Lanczos path that corrupted an earlier run's GP cells (2-8%
error, some rankings flipped) can never re-enter.
NN: retrains on the same per-rep design as the GP checkpoint so GP rep r and NN rep r share
the identical training design; this costs ~10,000 simulator calls per cell, hence a Slurm
job rather than a login run.
"""
import argparse
import hashlib
import os
import subprocess
import sys

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import torch
import gpytorch
import linear_operator
from scipy.stats import spearmanr

import _nn_ensemble_common as C
import nn_learning_curve as NLC   # safe: main() is __main__-guarded

# reproducible scoring: single-threaded BLAS so the Cholesky FP-reduction order is
# fixed (multi-thread reorders reductions -> ~0.04% jitter). OMP/MKL/OPENBLAS are
# also pinned in the sbatch (they must be set before BLAS init); this is the
# in-process belt-and-braces for torch's own intra-op pool.
torch.set_num_threads(1)

# CG threshold: raise well above any training size so gpytorch/linear_operator use
# exact Cholesky, never the CG/Lanczos solver that silently corrupted 31424393's GP
# cells (n_train=9000 > default max_cholesky_size 800 -> CG). applied per-solve via a
# context manager in gp_cell (the proven-exact path from _s1_cg_chol_check.py), which
# also asserts it holds -> the NumericalWarning did not fire on the contaminated sim74
# cells, so a warning-to-error guard alone is insufficient.
MAX_CHOL = 10_000_000

OUT_DIR = "results/stage2_posterior"
CKPT_DIR = "models_sweep_gp"


def _submodule_head():
    """current covid19_seir submodule commit — read at runtime so the provenance
    guard survives future switches without editing a hardcoded hash."""
    try:
        return subprocess.check_output(
            ["git", "-C", "CIS-seir/covid19_seir", "rev-parse", "HEAD"],
            text=True).strip()
    except Exception as e:
        raise SystemExit(f"FATAL: cannot read submodule HEAD for the provenance "
                         f"guard: {e}")


SUBMODULE_HEAD = _submodule_head()
KERNELS = ["rbf", "matern52", "matern32", "matern12", "ratquad"]
NN_MODELS = ["nn_tuned", "nn_diversified"]
N_TRAIN = 10_000
META_COLS = ("real_logpost", "log_prior", "log_likelihood", "test_sha")


# ── GP machinery: verbatim from gp_priorbox_recompute.py (cannot import — that
#    module parses argv at import time) ──────────────────────────────────────────
def make_kernel(name, n_dims):
    if   name == "rbf":      k = gpytorch.kernels.RBFKernel(ard_num_dims=n_dims)
    elif name == "matern52": k = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=n_dims)
    elif name == "matern32": k = gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=n_dims)
    elif name == "matern12": k = gpytorch.kernels.MaternKernel(nu=0.5, ard_num_dims=n_dims)
    elif name == "ratquad":  k = gpytorch.kernels.RQKernel(ard_num_dims=n_dims)
    else: raise ValueError(f"Unknown kernel: {name!r}")
    return gpytorch.kernels.ScaleKernel(k)


class GPModel(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood, kernel):
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = kernel
    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))


# ── design + denominators ─────────────────────────────────────────────────────
def load_design(sim):
    """returns (X float64 (1000,31), y_loglik float32 (1000,), test_sha) with the
    sha gate asserted. loads the authoritative bit-lossless .npz (not the CSV: to_csv
    is lossy and crashed 31424393's sim58 gate on a round-tripped first-row bit)."""
    path = f"{OUT_DIR}/test_design_sim{sim}.npz"
    if not os.path.exists(path):
        raise SystemExit(f"FATAL: {path} missing — rebuild designs with "
                         f"_s2_build_test_design.py before scoring.")
    dat = np.load(path, allow_pickle=False)
    names = [str(n) for n in dat["names"]]
    if names != C.CANONICAL_PARAMS:
        raise SystemExit(f"FATAL: {path} param order != canonical")
    X = np.ascontiguousarray(dat["X"], dtype=np.float64)
    y = dat["log_likelihood"].astype(np.float32)   # mirror prior-box float32 targets
    expect = str(dat["test_sha"])
    sha = hashlib.sha256(X[0].tobytes()).hexdigest()[:16]
    if sha != expect:
        raise SystemExit(f"FATAL: sha gate mismatch for sim {sim}: got {sha}, "
                         f"expected {expect}. Design changed; refusing to score.")
    # independent cross-check against test_design_gate.txt (catches an .npz replaced
    # without the gate, or vice-versa — the self-consistent npz check above would not).
    gate_path = f"{OUT_DIR}/test_design_gate.txt"
    gsha = None
    with open(gate_path) as fh:
        for line in fh:
            if line.startswith(f"sim{sim},"):
                gsha = line.split(",")[1]
                break
    if gsha is None:
        raise SystemExit(f"FATAL: sim{sim} not found in {gate_path}")
    if gsha != sha:
        raise SystemExit(f"FATAL: sim{sim} design sha {sha} != gate file {gsha}; "
                         f"gate and .npz disagree, refusing to score.")
    return X, y, sha


def load_denoms(sim):
    p = pd.read_csv(f"{OUT_DIR}/post_nrmse_denom.csv").set_index("sim")
    q = pd.read_csv("results/gp_priorbox/ext_nrmse_denom.csv").set_index("sim")
    return float(p.loc[sim, "post_nrmse_denom"]), float(q.loc[sim, "ext_nrmse_denom"])


def score(y_true, y_pred, post_denom, prior_denom):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    # spearman_post: reporting only — appended to the dict; the NRMSE/RMSE maths
    # above is untouched. this is the decisive quantity for MCMC: a constant offset
    # cancels in acceptance ratios, so what matters is whether the emulator ranks
    # the posterior points correctly. negative => ranks them backwards.
    rho_s = float(spearmanr(y_true, y_pred).statistic)
    return dict(nrmse_post_full_denom=rmse / post_denom,
                nrmse_prior_denom=rmse / prior_denom,
                rmse_nats=rmse,
                spearman_post=rho_s)


# ── cells ─────────────────────────────────────────────────────────────────────
def gp_cell(sim, kernel, rep, X, y, post_denom, prior_denom):
    path = f"{CKPT_DIR}/gp_{kernel}_sim{sim}_n{N_TRAIN}_rep{rep}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    # provenance guard (raise, never warn-and-continue): the archive holds 300
    # identically-named fork checkpoints. only schema_version>=3 carries the training
    # submodule commit; refuse anything not written by the current switched submodule.
    sv = int(ck.get("schema_version", 0))
    sc = ck.get("submodule_commit")
    if sv < 3 or sc != SUBMODULE_HEAD:
        raise SystemExit(
            f"FATAL: {path}: provenance check failed — schema_version={sv}, "
            f"submodule_commit={sc!r} != current submodule HEAD {SUBMODULE_HEAD!r}. "
            f"Refusing to score against a possibly fork-version checkpoint.")
    assert ck["kernel_name"] == kernel and int(ck["sim"]) == sim \
        and int(ck["n_train"]) == N_TRAIN and int(ck["rep_offset"]) == rep, \
        f"{path}: checkpoint metadata mismatch"
    Xc = torch.tensor(np.asarray(ck["X_train_std"]), dtype=torch.float64)
    yc = torch.tensor(np.asarray(ck["y_train_std"]), dtype=torch.float64)
    lik = gpytorch.likelihoods.GaussianLikelihood().double()
    gp = GPModel(Xc, yc, lik, make_kernel(kernel, C.N_PARAMS).double()).double()
    gp.load_state_dict(ck["gp_state_dict"])
    gp.eval(); lik.eval()
    Xn = (X - ck["X_mean"]) / ck["X_std"]           # float32 stats promote to float64
    n_tr = int(Xc.shape[0])                          # 9000 (10k design, 90/10 split)
    # exact Cholesky mean solve — force max_cholesky_size above n_train in both
    # gpytorch and linear_operator, and disable fast_pred_var. assert the effective
    # thresholds inside the context (the solver actually about to run): if either is
    # <= n_train a CG path could re-enter silently, so refuse to produce a number.
    with torch.no_grad(), \
         gpytorch.settings.fast_pred_var(False), \
         gpytorch.settings.max_cholesky_size(MAX_CHOL), \
         linear_operator.settings.max_cholesky_size(MAX_CHOL):
        eff_gp = gpytorch.settings.max_cholesky_size.value()
        eff_lo = linear_operator.settings.max_cholesky_size.value()
        assert eff_gp > n_tr and eff_lo > n_tr, (
            f"{path}: CG-GUARD FAILED — max_cholesky_size gpytorch={eff_gp} "
            f"linear_operator={eff_lo} not both > n_train={n_tr}; refusing to score "
            f"(a CG solve would silently corrupt this cell).")
        _confirm_solver(eff_gp, eff_lo, n_tr)
        mu = gp(torch.tensor(Xn, dtype=torch.float64)).mean.cpu().numpy()
    pred = mu * float(ck["y_std"]) + float(ck["y_mean"])
    # fitted ConstantMean in raw nats — the value the GP reverts toward far from
    # data. reporting only (dumped with the preds so the mean-reversion diagnostic
    # rho = (pred-mean)/(target-mean) is free); not used in scoring.
    fitted_mean_raw = (float(gp.mean_module.raw_constant.detach())
                       * float(ck["y_std"]) + float(ck["y_mean"]))
    return score(y, pred, post_denom, prior_denom), int(ck["lhs_seed"]), pred, fitted_mean_raw


_SOLVER_CONFIRMED = False


def _confirm_solver(eff_gp, eff_lo, n_tr):
    """print the exact-Cholesky guard values once per process (visible proof in the
    smoke/array logs that the CG path is closed)."""
    global _SOLVER_CONFIRMED
    if not _SOLVER_CONFIRMED:
        print(f"  [solver] EXACT Cholesky: max_cholesky_size gpytorch={eff_gp} "
              f"linear_operator={eff_lo} > n_train={n_tr}  (CG path closed)", flush=True)
        _SOLVER_CONFIRMED = True


_DESIGN_CACHE = {}


def _design(lp, sim, rep, lo, hi):
    """design_with_y costs ~10k simulator calls and is deterministic given
    (sim, n, rep) — both ensembles at the same rep share it, so cache per (sim, rep)
    rather than paying it twice."""
    key = (sim, rep)
    if key not in _DESIGN_CACHE:
        _DESIGN_CACHE[key] = NLC.design_with_y(lp, sim, N_TRAIN, rep, lo, hi)
    return _DESIGN_CACHE[key]


def nn_cell(sim, model_name, rep, X, y, post_denom, prior_denom,
            epochs, mlp_n_iter, search_epochs, device):
    lp = NLC.setup_sim(sim)
    lo, hi = NLC.lhs_bounds(sim)
    # same family-B design as the GP checkpoint for this rep (~10k simulator calls)
    X_pool, y_loglik, seed = _design(lp, sim, rep, lo, hi)
    idx_tr, idx_val = NLC.in_design_split(len(X_pool), sim)
    X_tr, X_val = X_pool[idx_tr], X_pool[idx_val]
    y_tr, y_val = y_loglik[idx_tr], y_loglik[idx_val]
    stats = C.standardise_fit(X_tr, y_tr)
    X_tr_std = C.standardise_apply(X_tr, stats)
    X_val_std = C.standardise_apply(X_val, stats)
    y_tr_std = ((y_tr - float(stats["y_mean"])) / float(stats["y_std"])).astype(np.float32)
    if model_name == "nn_tuned":
        members, _ = NLC.train_nn_tuned(X_tr_std, y_tr_std, X_val_std, y_val, stats,
                                        sim, N_TRAIN, rep, mlp_n_iter, search_epochs,
                                        epochs, device)
    elif model_name == "nn_diversified":
        members, _ = NLC.train_nn_diversified(X_tr_std, y_tr_std, X_val_std, y_val,
                                              stats, epochs, device)
    else:
        raise ValueError(model_name)
    pred = NLC.ensemble_mean_only(members, X, stats, device)
    # NN has no ConstantMean to revert toward -> fitted_mean_raw is NaN for NN cells
    return score(y, pred, post_denom, prior_denom), int(seed), pred, float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, required=True, choices=[74, 58, 2])
    ap.add_argument("--family", required=True, choices=["gp", "nn"])
    ap.add_argument("--curves", nargs="+", default=None,
                    help="kernels (gp) or models (nn); default = all for the family")
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--mlp-n-iter", type=int, default=30)
    ap.add_argument("--search-epochs", type=int, default=30)
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preds-dir", default=f"{OUT_DIR}/preds",
                    help="per-cell prediction dumps (reporting only)")
    ap.add_argument("--no-dump-preds", action="store_true",
                    help="skip per-point prediction dumping")
    args = ap.parse_args()

    cuda_ok = torch.cuda.is_available()
    if args.require_cuda and not cuda_ok:
        sys.exit("FATAL: --require-cuda set but no CUDA.")
    device = torch.device("cuda" if cuda_ok else "cpu")

    curves = args.curves or (KERNELS if args.family == "gp" else NN_MODELS)
    X, y, sha = load_design(args.sim)
    post_denom, prior_denom = load_denoms(args.sim)
    print(f"=== stage2 sim={args.sim} family={args.family} curves={curves} "
          f"reps={args.reps} device={device} ===")
    print(f"  sha-gate OK: {sha}   N_test={len(X)}")
    print(f"  post_denom(full-20k)={post_denom!r}   prior_denom={prior_denom!r}")

    if not args.no_dump_preds:
        os.makedirs(args.preds_dir, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = args.out or f"{OUT_DIR}/scores_{args.family}_sim{args.sim}.csv"
    cols = ["sim", "family", "curve", "rep_offset", "lhs_seed",
            "nrmse_post_full_denom", "nrmse_prior_denom", "rmse_nats",
            "spearman_post", "post_denom", "prior_denom", "test_sha"]

    def flush(rows):
        """rewrite the CSV atomically after every cell, so a kill at cell k leaves
        all k completed cells on disk (31424393 lost gp sim2's 20 done cells by
        writing only at the end). tmp+rename => no half-written file is ever read."""
        tmp = out + ".tmp"
        pd.DataFrame(rows)[cols].to_csv(tmp, index=False)
        os.replace(tmp, out)

    rows = []
    for curve in curves:
        for rep in args.reps:
            if args.family == "gp":
                s, seed, pred, fmean = gp_cell(args.sim, curve, rep, X, y,
                                               post_denom, prior_denom)
            else:
                s, seed, pred, fmean = nn_cell(args.sim, curve, rep, X, y,
                                               post_denom, prior_denom, args.epochs,
                                               args.mlp_n_iter, args.search_epochs, device)
            if not np.isfinite(s["rmse_nats"]) or not np.all(np.isfinite(pred)):
                raise SystemExit(f"FATAL: non-finite result for {args.family} "
                                 f"{curve} sim{args.sim} rep{rep}; refusing to write.")
            rows.append(dict(sim=args.sim, family=args.family.upper(), curve=curve,
                             rep_offset=rep, lhs_seed=seed,
                             post_denom=post_denom, prior_denom=prior_denom,
                             test_sha=sha, **s))
            flush(rows)                              # <-- incremental, per cell
            # reporting-only: dump per-point predictions alongside targets
            # nothing above depends on this; the scored quantities are unaffected.
            if not args.no_dump_preds:
                pf = (f"{args.preds_dir}/{args.family}_{curve}_sim{args.sim}"
                      f"_rep{rep}.csv")
                pd.DataFrame(dict(
                    point_idx=np.arange(len(y)),
                    target_loglik=y,
                    pred_loglik=np.asarray(pred, dtype=np.float64),
                    fitted_mean_raw=fmean,      # GP ConstantMean (raw nats); NaN for NN
                )).to_csv(pf, index=False)
            print(f"  {curve:<15} rep{rep}: rmse_nats={s['rmse_nats']:.3f}  "
                  f"nrmse_post_full_denom={s['nrmse_post_full_denom']:.4f}  "
                  f"nrmse_prior_denom={s['nrmse_prior_denom']:.6f}  "
                  f"spearman_post={s['spearman_post']:+.4f}  seed={seed}", flush=True)

    print(f"\nwrote {out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
