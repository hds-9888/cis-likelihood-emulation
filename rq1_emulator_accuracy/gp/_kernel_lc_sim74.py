"""multi-design kernel learning-curve and argmax phantom-peak sweep for one dataset (SIM
below), reading the pre-built sets A and B from disk so no simulator calls are needed.

grid: sizes {500,1000,5000,10000} x kernels {rbf, matern52/32/12, ratquad} (ARD) x 5 reps.
per cell it trains an ExactGP and records in-design held-out NRMSE, external LHS-NRMSE on a
fixed test set, Bevins-Wilkinson bias/scatter at sets A and B, and an argmax screen (Sobol +
L-BFGS-B refine of the top 10) that exposes phantom peaks.

the script produces the evidence for the kernel-selection verdict; it does not pick a kernel.
"""
import os, sys, time, argparse, warnings
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import torch
import gpytorch
import scipy.linalg
import scipy.optimize
from scipy.stats import qmc
from joblib import Parallel, delayed

from config import *

SIM = 74
N_TRAIN_TARGET = 10000   # for in-design split seed (matches 33/37 convention)
DEVICE_TRAIN = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_EVAL = torch.device("cpu")
OUT_DIR = f"results/kernel_learning_curve_sim{SIM}"
os.makedirs(OUT_DIR, exist_ok=True)

# argmax recipe — verbatim from 38
N_SOBOL_SEED = 5000
N_REFINE_TOP = 10
LBFGS_MAXITER = 30
SOBOL_SEED = 0

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true",
                help="One kernel × one size × 2 reps + seed-diversity print")
ap.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 5000, 10000])
ap.add_argument("--kernels", nargs="+",
                default=["rbf", "matern52", "matern32", "matern12", "ratquad"])
ap.add_argument("--rep-offsets", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--n-iter", type=int, default=200)
ap.add_argument("--n-lhs-test", type=int, default=1000)
ARGS = ap.parse_args()
N_ITER = ARGS.n_iter

if ARGS.smoke:
    ARGS.kernels = ["rbf"]
    ARGS.sizes = [500]
    ARGS.rep_offsets = [1, 2]
    N_ITER = 50

print(f"=== sim-{SIM} kernel learning-curve + argmax sweep ===")
print(f"  DEVICE_TRAIN={DEVICE_TRAIN}, DEVICE_EVAL={DEVICE_EVAL}, n_iter={N_ITER}")
print(f"  sizes:        {ARGS.sizes}")
print(f"  kernels:      {ARGS.kernels}")
print(f"  rep_offsets:  {ARGS.rep_offsets}")
print(f"  argmax: Sobol={N_SOBOL_SEED} seed={SOBOL_SEED}, refine top-{N_REFINE_TOP}, "
      f"L-BFGS-B maxiter={LBFGS_MAXITER}")
print(f"  total cells:  {len(ARGS.kernels) * len(ARGS.sizes) * len(ARGS.rep_offsets)}")

# ── sim-0 simulator setup ──
data_sim = pd.read_csv("data/sim_output.csv", dtype={"age":"string"},
                       parse_dates=["date"], index_col=0)
ds = data_sim[data_sim["sim"] == SIM]
lp = PROBABILISTIC_MODEL_CLASS(model,
    ds["obs_positives"].values.reshape((N_DAYS, N_STRATA)),
    ds["num_tests"].values.reshape((N_DAYS, N_STRATA)), PRIORS)
PARAM_NAMES = lp.get_param_names()
N_PARAMS = lp.n_params


def call_logposterior(theta):
    try: return float(np.atleast_1d(lp(theta)).flatten()[0])
    except Exception: return float("nan")


def call_logprior(theta):
    return float(np.atleast_1d(lp.param_array_to_dict(theta)[0])[0])


def analytic_log_prior(X):
    return np.asarray(Parallel(n_jobs=-1)(
        delayed(call_logprior)(t) for t in X))


# ── per-rep LHS design generator + recorded seed ──
def lhs_seed(n_train, rep_offset):
    return SIM * 1_000_000 + n_train + rep_offset


# LHS box bounds (same as 02 / 37: per-feature 0.5/99.5 percentile of 10k prior draws)
print("\nEstimating LHS bounds from 10,000 prior draws (one-time setup)...")
_rng_calib = np.random.default_rng(42)
calib_samples = []
for _ in range(10_000):
    d = {k: v.draw_from_prior(random_state=_rng_calib) for k, v in PRIORS.items()}
    calib_samples.append(lp.param_value_dict_to_array(d))
calib = np.array(calib_samples)
LHS_LOWER = np.percentile(calib, 0.5,  axis=0)
LHS_UPPER = np.percentile(calib, 99.5, axis=0)


def generate_design(n_train, rep_offset):
    seed = lhs_seed(n_train, rep_offset)
    sampler = qmc.LatinHypercube(d=N_PARAMS, seed=seed)
    X = qmc.scale(sampler.random(n=n_train), LHS_LOWER, LHS_UPPER).astype(np.float32)
    return X, seed


# seed-diversity sanity print
X1, s1 = generate_design(500, 1)
X2, s2 = generate_design(500, 2)
print(f"\nSeed-diversity sanity at n=500:")
print(f"  seed {s1} first row: {X1[0, :5]}")
print(f"  seed {s2} first row: {X2[0, :5]}")
print(f"  any identical rows across the two designs? "
      f"{any((X1[i] == X2).all(1).any() for i in range(min(5, len(X1))))}")
print(f"  L1 distance between centroids: {np.abs(X1.mean(0) - X2.mean(0)).sum():.4f}")


# ── GP machinery (verbatim from 33/37) ──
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


def train_gp_cell(kernel_name, X_pool, y_pool_loglik, X_ext_test, y_ext_test_loglik):
    """train + evaluate one cell. 90/10 split with seed=SIM*100+N_TRAIN_target — same
    as 33/37 (=> sim 0 split seed = 10000)."""
    rng = np.random.RandomState(SIM * 100 + N_TRAIN_TARGET)
    perm = rng.permutation(len(X_pool))
    n_val = int(len(X_pool) * 0.1)
    idx_val, idx_tr = perm[:n_val], perm[n_val:]
    X_tr, X_val = X_pool[idx_tr], X_pool[idx_val]
    y_tr, y_val = y_pool_loglik[idx_tr], y_pool_loglik[idx_val]
    X_mean = X_tr.mean(0); X_std = X_tr.std(0); X_std[X_std == 0] = 1.0
    y_mean = float(y_tr.mean()); y_std = float(y_tr.std()) or 1.0
    X_tr_std = (X_tr  - X_mean) / X_std
    X_val_std = (X_val - X_mean) / X_std
    y_tr_std = (y_tr  - y_mean) / y_std

    torch.manual_seed(0)
    X_t = torch.tensor(X_tr_std, dtype=torch.float32, device=DEVICE_TRAIN)
    y_t = torch.tensor(y_tr_std, dtype=torch.float32, device=DEVICE_TRAIN)
    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(DEVICE_TRAIN)
    kernel = make_kernel(kernel_name, N_PARAMS).to(DEVICE_TRAIN)
    gp = GPModel(X_t, y_t, likelihood, kernel).to(DEVICE_TRAIN)
    gp.train(); likelihood.train()
    opt = torch.optim.Adam(gp.parameters(), lr=0.05)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, gp)
    t0 = time.perf_counter()
    for _ in range(N_ITER):
        opt.zero_grad(); loss = -mll(gp(X_t), y_t)
        loss.backward(); opt.step()
    gp.eval(); likelihood.eval()
    X_v_t = torch.tensor(X_val_std, dtype=torch.float32, device=DEVICE_TRAIN)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        y_val_pred_std = gp(X_v_t).mean.cpu().numpy()
    y_val_pred = y_val_pred_std * y_std + y_mean
    in_design_rmse = float(np.sqrt(np.mean((y_val_pred - y_val) ** 2)))
    in_design_nrmse = float(in_design_rmse / (y_val.max() - y_val.min()))
    train_time = time.perf_counter() - t0

    # rehydrate on CPU/float64 (33's pattern)
    sd_gp = {k: v.detach().to("cpu").double() for k, v in gp.state_dict().items()}
    sd_lk = {k: v.detach().to("cpu").double() for k, v in likelihood.state_dict().items()}
    Xc = torch.tensor(X_tr_std, dtype=torch.float64, device=DEVICE_EVAL)
    yc = torch.tensor(y_tr_std, dtype=torch.float64, device=DEVICE_EVAL)
    lik_eval = gpytorch.likelihoods.GaussianLikelihood().double().to(DEVICE_EVAL)
    lik_eval.load_state_dict(sd_lk)
    kernel_eval = make_kernel(kernel_name, N_PARAMS).double().to(DEVICE_EVAL)
    gp_eval = GPModel(Xc, yc, lik_eval, kernel_eval).double().to(DEVICE_EVAL)
    gp_eval.load_state_dict(sd_gp)
    gp_eval.eval(); lik_eval.eval()

    # external LHS-NRMSE on the fixed 1k test set (same ruler across all cells)
    Xn_test = (X_ext_test - X_mean) / X_std
    Xt_test = torch.tensor(Xn_test, dtype=torch.float64, device=DEVICE_EVAL)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        ext_pred = (gp_eval(Xt_test).mean.cpu().numpy() * y_std + y_mean)
    ext_rmse = float(np.sqrt(np.mean((ext_pred - y_ext_test_loglik) ** 2)))
    ext_nrmse = float(ext_rmse / (y_ext_test_loglik.max() - y_ext_test_loglik.min()))

    return (gp_eval, X_mean, X_std, y_mean, y_std,
            in_design_nrmse, ext_nrmse, train_time)


# ── B&O eval ──
def predict_joint(gp, X_norm, ym, ys):
    X_t = torch.tensor(X_norm, dtype=torch.float64, device=DEVICE_EVAL)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        post = gp(X_t)
        mu_std = post.mean.cpu().numpy()
        cov_std = post.covariance_matrix.cpu().numpy()
    mu = mu_std * ys + ym
    Sigma = cov_std * (ys ** 2)
    Sigma = 0.5 * (Sigma + Sigma.T)
    jitter = 1e-8 * np.trace(Sigma) / Sigma.shape[0]
    Sigma = Sigma + jitter * np.eye(Sigma.shape[0])
    return mu, Sigma


def predict_mean_only(gp, X_norm, ym, ys, batch=2000):
    out = []
    for j in range(0, len(X_norm), batch):
        xb = torch.tensor(X_norm[j:j+batch], dtype=torch.float64, device=DEVICE_EVAL)
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            out.append(gp(xb).mean.cpu().numpy())
    return np.concatenate(out) * ys + ym


def piv_chol_DMD(Sigma, residual):
    L, piv, rank, info = scipy.linalg.lapack.dpstrf(Sigma, lower=1, tol=-1)
    if info < 0: raise RuntimeError(f"dpstrf failed: info={info}")
    m_eff = int(rank)
    if m_eff <= 0: return float("nan"), 0
    perm = np.asarray(piv) - 1
    r_perm = residual[perm]
    L_eff = np.tril(L[:m_eff, :m_eff])
    u = scipy.linalg.solve_triangular(L_eff, r_perm[:m_eff], lower=True)
    return float((u ** 2).sum()), m_eff


def bo_at(gp, Xm, Xs, ym, ys, X_v, y_v_logpost, logprior_v):
    X_norm = (X_v - Xm) / Xs
    mu_pred, Sigma_pred = predict_joint(gp, X_norm, ym, ys)
    mu_logpost = mu_pred + logprior_v
    residual = y_v_logpost - mu_logpost
    sigma_marg = np.sqrt(np.clip(np.diag(Sigma_pred), 1e-30, None))
    D = residual / sigma_marg
    DMD, m_eff = piv_chol_DMD(Sigma_pred.copy(), residual.copy())
    return dict(
        mean_D=float(D.mean()), sd_D=float(D.std(ddof=1)),
        frac_abs_D_gt2=float(np.mean(np.abs(D) > 2)),
        sigma_mean=float(sigma_marg.mean()),
        DMD=float(DMD), m_eff=int(m_eff),
        DMD_over_m_eff=float(DMD / m_eff) if m_eff > 0 else float("nan"),
    )


def argmax_pre_screen(gp, Xm, Xs, ym, ys, X_box_lo, X_box_hi):
    sob = qmc.Sobol(d=N_PARAMS, scramble=True, seed=SOBOL_SEED)
    Xc = qmc.scale(sob.random(n=N_SOBOL_SEED), X_box_lo, X_box_hi).astype(np.float64)
    Xc_norm = (Xc - Xm) / Xs
    mu_loglik = predict_mean_only(gp, Xc_norm, ym, ys)
    lpr = analytic_log_prior(Xc)
    mu_logpost = mu_loglik + lpr
    top_idx = np.argsort(-mu_logpost)[:N_REFINE_TOP]

    def neg_mu(x):
        x = np.clip(x, X_box_lo, X_box_hi)
        xn = ((x - Xm) / Xs).reshape(1, -1)
        m = float(predict_mean_only(gp, xn, ym, ys)[0])
        return -(m + call_logprior(x))

    best_x = None; best_mu = -np.inf; n_fail = 0
    for j in top_idx:
        try:
            res = scipy.optimize.minimize(
                neg_mu, Xc[j].copy(), method="L-BFGS-B",
                bounds=list(zip(X_box_lo, X_box_hi)),
                options={"maxiter": LBFGS_MAXITER, "disp": False})
            if -res.fun > best_mu:
                best_mu = -res.fun; best_x = res.x
        except Exception: n_fail += 1
    if best_x is None:
        j_best = int(np.argmax(mu_logpost))
        best_x = Xc[j_best]; best_mu = float(mu_logpost[j_best])
    best_x = np.clip(best_x, X_box_lo, X_box_hi)
    bn = ((best_x - Xm) / Xs).reshape(1, -1)
    pred_loglik = float(predict_mean_only(gp, bn, ym, ys)[0])
    pred_logprior = call_logprior(best_x)
    pred_logpost = pred_loglik + pred_logprior
    bn_t = torch.tensor(bn, dtype=torch.float64, device=DEVICE_EVAL)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        post = gp(bn_t)
        sigma_at_argmax = float(post.variance.sqrt().item()) * ys
    true_logpost = call_logposterior(best_x)
    gap = pred_logpost - true_logpost
    D_argmax = (true_logpost - pred_logpost) / max(sigma_at_argmax, 1e-9)
    return dict(
        pred_logpost=pred_logpost, true_logpost=true_logpost,
        sigma_at_argmax=sigma_at_argmax, D_argmax=D_argmax,
        gap=gap, n_lbfgs_fail=n_fail,
    )


# ── pre-built sets A and B (no simulator calls needed) ──
print("\nLoading pre-built sets A and B (random_seed0, broken-MCMC)...")
dfA = pd.read_csv(f"data/setA_sim{SIM}.csv")
dfB = pd.read_csv(f"data/setB_sim{SIM}.csv")
X_A = dfA[PARAM_NAMES].values.astype(np.float64)
y_A_logpost = dfA["true_logpost"].values.astype(np.float64)
logprior_A = dfA["true_logprior"].values.astype(np.float64)
X_B = dfB[PARAM_NAMES].values.astype(np.float64)
y_B_logpost = dfB["true_logpost"].values.astype(np.float64)
logprior_B = dfB["true_logprior"].values.astype(np.float64)
print(f"  set A: N={len(X_A)}  source={dfA.source.iloc[0]}")
print(f"  set B: N={len(X_B)}  source={dfB.source.iloc[0]}")


# ── fixed external LHS-NRMSE test set ──
EXT_TEST_SEED = 99_999_999
print(f"\nBuilding fixed external LHS-NRMSE test set (N={ARGS.n_lhs_test}, seed={EXT_TEST_SEED})...")
ext_sampler = qmc.LatinHypercube(d=N_PARAMS, seed=EXT_TEST_SEED)
X_test_lhs = qmc.scale(ext_sampler.random(n=ARGS.n_lhs_test),
                       LHS_LOWER, LHS_UPPER).astype(np.float64)
print(f"  evaluating simulator at {ARGS.n_lhs_test} test points...")
t0 = time.perf_counter()
y_test_lhs_logpost = np.asarray(Parallel(n_jobs=-1)(
    delayed(call_logposterior)(t) for t in X_test_lhs))
test_finite = np.isfinite(y_test_lhs_logpost)
X_test_lhs = X_test_lhs[test_finite]
y_test_lhs_logpost = y_test_lhs_logpost[test_finite]
y_test_lhs_logprior = analytic_log_prior(X_test_lhs)
y_test_lhs_loglik = (y_test_lhs_logpost - y_test_lhs_logprior).astype(np.float32)
print(f"  done in {time.perf_counter()-t0:.1f}s, N={len(X_test_lhs)} finite, "
      f"log-LIK range [{y_test_lhs_loglik.min():.0f}, {y_test_lhs_loglik.max():.0f}]")


# ── per-size pool generation (shared across kernels) ──
print("\n=== generating fresh LHS designs + simulator evaluations per size ===")
pools_by_size = {}
for n in ARGS.sizes:
    print(f"\n[size n = {n}]  generating {len(ARGS.rep_offsets)} fresh LHS designs...")
    pools_by_size[n] = []
    for rep_offset in ARGS.rep_offsets:
        X_design, seed = generate_design(n, rep_offset)
        t0 = time.perf_counter()
        y_logpost = np.asarray(Parallel(n_jobs=-1)(
            delayed(call_logposterior)(t) for t in X_design))
        n_finite = int(np.isfinite(y_logpost).sum())
        if n_finite < len(X_design):
            print(f"  rep_offset={rep_offset} seed={seed}: {n_finite}/{len(X_design)} finite "
                  f"(non-finite rows dropped)")
            finite_mask = np.isfinite(y_logpost)
            X_design = X_design[finite_mask]
            y_logpost = y_logpost[finite_mask]
        y_logprior = analytic_log_prior(X_design)
        y_loglik = (y_logpost - y_logprior).astype(np.float32)
        pools_by_size[n].append((rep_offset, seed, X_design, y_loglik))
        print(f"  rep_offset={rep_offset} seed={seed}: simulator {time.perf_counter()-t0:.1f}s   "
              f"log-LIK range [{y_loglik.min():.0f}, {y_loglik.max():.0f}]")


# ── sweep loop ──
print("\n=== running sweep: kernels × sizes × reps ===")
rows_bo = []
rows_arg = []
for kn in ARGS.kernels:
    for n in ARGS.sizes:
        for (rep_offset, seed, X_pool, y_pool_ll) in pools_by_size[n]:
            print(f"\n  [{kn}  n={n}  rep_offset={rep_offset}  seed={seed}]")
            (gp, Xm, Xs, ym, ys,
             in_design_nrmse, ext_nrmse, t_train) = train_gp_cell(
                kn, X_pool, y_pool_ll, X_test_lhs, y_test_lhs_loglik)
            d_A = bo_at(gp, Xm, Xs, ym, ys, X_A, y_A_logpost, logprior_A)
            d_B = bo_at(gp, Xm, Xs, ym, ys, X_B, y_B_logpost, logprior_B)
            X_box_lo = X_pool.min(0).astype(np.float64)
            X_box_hi = X_pool.max(0).astype(np.float64)
            t_a = time.perf_counter()
            am = argmax_pre_screen(gp, Xm, Xs, ym, ys, X_box_lo, X_box_hi)
            t_argmax = time.perf_counter() - t_a

            print(f"    train_time={t_train:.1f}s  argmax_time={t_argmax:.1f}s  "
                  f"in_NRMSE={in_design_nrmse:.4f}  ext_NRMSE={ext_nrmse:.4f}")
            print(f"    A: mean(D)={d_A['mean_D']:+.3f}  DMD/m_eff={d_A['DMD_over_m_eff']:.3f}")
            print(f"    B: mean(D)={d_B['mean_D']:+.3f}  sd(D)={d_B['sd_D']:.3f}  "
                  f"|D|>2={d_B['frac_abs_D_gt2']:.1%}  DMD/m_eff={d_B['DMD_over_m_eff']:.3f}")
            print(f"    argmax: pred={am['pred_logpost']:+.0f}  true={am['true_logpost']:+.1f}  "
                  f"gap={am['gap']:+.0f}  σ={am['sigma_at_argmax']:.0f}  D={am['D_argmax']:+.2f}")

            rows_bo.append(dict(
                kernel=kn, n_train=n, rep_offset=rep_offset, lhs_seed=seed,
                train_time_s=t_train,
                in_design_val_nrmse_lhs=in_design_nrmse,
                ext_val_nrmse_lhs=ext_nrmse,
                A_mean_D=d_A["mean_D"], A_sd_D=d_A["sd_D"],
                A_DMD_over_m_eff=d_A["DMD_over_m_eff"], A_sigma_mean=d_A["sigma_mean"],
                B_mean_D=d_B["mean_D"], B_sd_D=d_B["sd_D"],
                B_frac_abs_D_gt2=d_B["frac_abs_D_gt2"],
                B_DMD_over_m_eff=d_B["DMD_over_m_eff"], B_sigma_mean=d_B["sigma_mean"],
            ))
            rows_arg.append(dict(
                kernel=kn, n_train=n, rep_offset=rep_offset, lhs_seed=seed,
                train_time_s=t_train, argmax_time_s=t_argmax,
                pred_logpost=am["pred_logpost"], true_logpost=am["true_logpost"],
                sigma_at_argmax=am["sigma_at_argmax"], D_argmax=am["D_argmax"],
                gap=am["gap"], n_refine_failed=am["n_lbfgs_fail"],
            ))

# ── save raw ──
df_bo = pd.DataFrame(rows_bo)
df_bo.to_csv(f"{OUT_DIR}/raw.csv", index=False)
print(f"\nSaved {OUT_DIR}/raw.csv  ({len(df_bo)} rows)")
df_arg = pd.DataFrame(rows_arg)
df_arg.to_csv(f"{OUT_DIR}/argmax_raw.csv", index=False)
print(f"Saved {OUT_DIR}/argmax_raw.csv  ({len(df_arg)} rows)")


# ── aggregate ──
agg_bo = df_bo.groupby(["kernel", "n_train"]).agg(
    n_reps=("rep_offset", "count"),
    in_design_nrmse_mean=("in_design_val_nrmse_lhs", "mean"),
    ext_nrmse_mean=("ext_val_nrmse_lhs", "mean"),
    A_mean_D_mean=("A_mean_D", "mean"), A_mean_D_sd=("A_mean_D", "std"),
    B_mean_D_mean=("B_mean_D", "mean"), B_mean_D_sd=("B_mean_D", "std"),
    B_mean_D_min=("B_mean_D", "min"),   B_mean_D_max=("B_mean_D", "max"),
    B_frac_abs_D_gt2_mean=("B_frac_abs_D_gt2", "mean"),
    B_DMD_over_m_eff_mean=("B_DMD_over_m_eff", "mean"),
).reset_index()
agg_bo.to_csv(f"{OUT_DIR}/aggregated.csv", index=False)
print(f"Saved {OUT_DIR}/aggregated.csv  ({len(agg_bo)} rows)")

agg_arg = df_arg.groupby(["kernel", "n_train"]).agg(
    n_reps=("rep_offset", "count"),
    gap_mean=("gap", "mean"), gap_sd=("gap", "std"),
    gap_min=("gap", "min"),   gap_max=("gap", "max"),
    D_argmax_mean=("D_argmax", "mean"), D_argmax_sd=("D_argmax", "std"),
    sigma_at_argmax_mean=("sigma_at_argmax", "mean"),
).reset_index()
agg_arg.to_csv(f"{OUT_DIR}/argmax_aggregated.csv", index=False)
print(f"Saved {OUT_DIR}/argmax_aggregated.csv  ({len(agg_arg)} rows)")


# ── headline tables ──
SIZES = sorted(ARGS.sizes)
KERNELS = ARGS.kernels

print("\n" + "="*88)
print("=== set-B mean(D) — kernels × sizes (mean ± sd over reps) ===")
print("="*88)
print(f"{'kernel':<10} " + " ".join(f"  n={n:>5d}        " for n in SIZES))
for kn in KERNELS:
    parts = [f"{kn:<10}"]
    for n in SIZES:
        r = agg_bo[(agg_bo.kernel == kn) & (agg_bo.n_train == n)]
        if len(r):
            m = float(r["B_mean_D_mean"].iloc[0])
            s = float(r["B_mean_D_sd"].iloc[0])
            parts.append(f" {m:+7.3f} ± {s:.3f}")
        else:
            parts.append("       —      ")
    print(" ".join(parts))

print("\n=== argmax gap (nats) — kernels × sizes (mean ± sd over reps) ===")
print(f"{'kernel':<10} " + " ".join(f"  n={n:>5d}        " for n in SIZES))
for kn in KERNELS:
    parts = [f"{kn:<10}"]
    for n in SIZES:
        r = agg_arg[(agg_arg.kernel == kn) & (agg_arg.n_train == n)]
        if len(r):
            m = float(r["gap_mean"].iloc[0])
            s = float(r["gap_sd"].iloc[0]) if r["n_reps"].iloc[0] > 1 else 0.0
            parts.append(f" {m:+7.0f} ± {s:5.0f}")
        else:
            parts.append("       —      ")
    print(" ".join(parts))


# ── canonical-vs-band comparison at n=10k (the decisive check) ──
if 10000 in ARGS.sizes:
    print("\n=== CANONICAL-vs-BAND at n=10k for set-B mean(D) ===")
    print("  (does the stage-3 single-design value sit inside the across-design band?)")
    print("  Reading stage-3 canonicals from results/kernel_sweep_sim0/kernel_sweep.csv")
    try:
        canB = pd.read_csv("results/kernel_sweep_sim0/kernel_sweep.csv")
        canB = canB[canB.validation_set == "B_chains"].set_index("kernel")
        print(f"  {'kernel':<10}  {'canonical':>10}  {'band [min, max]':>22}  "
              f"{'band mean ± sd':>18}  verdict")
        for kn in KERNELS:
            r = agg_bo[(agg_bo.kernel == kn) & (agg_bo.n_train == 10000)]
            if len(r) == 0 or kn not in canB.index: continue
            bmin = float(r["B_mean_D_min"].iloc[0])
            bmax = float(r["B_mean_D_max"].iloc[0])
            bm = float(r["B_mean_D_mean"].iloc[0])
            bs = float(r["B_mean_D_sd"].iloc[0])
            can_v = float(canB.loc[kn, "mean_D"])
            inside = bmin <= can_v <= bmax
            z = (can_v - bm) / bs if bs > 0 else float("nan")
            verdict = "INSIDE " if inside else "OUTSIDE"
            print(f"  {kn:<10}  {can_v:>+10.3f}  [{bmin:>+8.3f}, {bmax:>+8.3f}]  "
                  f"{bm:>+8.3f} ± {bs:.3f}   {verdict}  ({z:+.1f} sd)")
    except Exception as e:
        print(f"  could not read canonicals: {e}")

    print("\n=== CANONICAL-vs-BAND at n=10k for argmax gap ===")
    try:
        canG = pd.read_csv("results/kernel_sweep_sim0/argmax_screen.csv").set_index("kernel")
        print(f"  {'kernel':<10}  {'canonical':>10}  {'band [min, max]':>22}  "
              f"{'band mean ± sd':>20}  verdict")
        for kn in KERNELS:
            r = agg_arg[(agg_arg.kernel == kn) & (agg_arg.n_train == 10000)]
            if len(r) == 0 or kn not in canG.index: continue
            bmin = float(r["gap_min"].iloc[0])
            bmax = float(r["gap_max"].iloc[0])
            bm = float(r["gap_mean"].iloc[0])
            bs = float(r["gap_sd"].iloc[0])
            can_v = float(canG.loc[kn, "gap"])
            inside = bmin <= can_v <= bmax
            z = (can_v - bm) / bs if bs > 0 else float("nan")
            verdict = "INSIDE " if inside else "OUTSIDE"
            print(f"  {kn:<10}  {can_v:>+10.0f}  [{bmin:>+8.0f}, {bmax:>+8.0f}]  "
                  f"{bm:>+8.0f} ± {bs:5.0f}   {verdict}  ({z:+.1f} sd)")
    except Exception as e:
        print(f"  could not read canonicals: {e}")

print("\nDone.")
