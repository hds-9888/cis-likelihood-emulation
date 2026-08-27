"""wrap each selected emulator as loglik_emulated(theta) -> float (nats), at a single
parameter vector on the transformed inference scale.

GP path reproduces stage2_score.py:gp_cell exactly (float64, exact Cholesky, mean only)
but evaluated the fast way: the GPyTorch exact predictive mean is
    mu_std(x*) = m + k(x*, X_train_std) @ alpha,   alpha = (K_XX + sigma^2 I)^{-1}(y - m)
where alpha is GPyTorch's cached mean_cache, extracted once after a warm-up call. per call
we then evaluate only the kernel cross-covariance (O(n)) and a dot product, not the full
prediction machinery. pred = mu_std * y_std + y_mean. input is standardised by the
checkpoint's (X_mean, X_std); targets were standardised at training, so we invert the same
way with y_mean/y_std. no predictive variance.

objects loaded from the per-rep checkpoint
models_sweep_gp/gp_{kernel}_sim{S}_n10000_rep{r}.pt (schema_version 3, submodule bc75907):
    X_train_std, y_train_std : standardised training design + targets (float64)
    X_mean, X_std            : input scaler (per-dim), applied as (theta - X_mean)/X_std
    y_mean, y_std            : target scaler, inverted as mu*y_std + y_mean
    gp_state_dict            : kernel hyperparameters + likelihood noise
"""
import numpy as np
import torch
import gpytorch

import _nn_ensemble_common as C

MAX_CHOL = 10_000_000
CKPT_DIR = "models_sweep_gp"


def make_kernel(name, d):
    if   name == "rbf":      k = gpytorch.kernels.RBFKernel(ard_num_dims=d)
    elif name == "matern52": k = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=d)
    elif name == "matern32": k = gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=d)
    elif name == "matern12": k = gpytorch.kernels.MaternKernel(nu=0.5, ard_num_dims=d)
    elif name == "ratquad":  k = gpytorch.kernels.RQKernel(ard_num_dims=d)
    else: raise ValueError(name)
    return gpytorch.kernels.ScaleKernel(k)


class GPModel(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood, kernel):
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = kernel
    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))


def build_gp_wrapper(kernel, sim, rep, n_train=10000):
    """return (loglik_emulated, meta); fast float64 predictive mean, reproduces gp_cell."""
    path = f"{CKPT_DIR}/gp_{kernel}_sim{sim}_n{n_train}_rep{rep}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    Xc = torch.tensor(np.asarray(ck["X_train_std"]), dtype=torch.float64)
    yc = torch.tensor(np.asarray(ck["y_train_std"]), dtype=torch.float64)
    lik = gpytorch.likelihoods.GaussianLikelihood().double()
    gp = GPModel(Xc, yc, lik, make_kernel(kernel, C.N_PARAMS).double()).double()
    gp.load_state_dict(ck["gp_state_dict"]); gp.eval(); lik.eval()
    Xm = torch.tensor(np.asarray(ck["X_mean"]), dtype=torch.float64)
    Xs = torch.tensor(np.asarray(ck["X_std"]), dtype=torch.float64)
    y_mean = float(ck["y_mean"]); y_std = float(ck["y_std"])
    covar = gp.covar_module
    mean_const = gp.mean_module.constant.detach().double().reshape(())

    # warm-up: one prediction populates GPyTorch's mean_cache (the O(n^3) solve happens
    # here, once, outside the timed path); then extract alpha = mean_cache.
    ctx = (torch.no_grad(), gpytorch.settings.fast_pred_var(False),
           gpytorch.settings.max_cholesky_size(MAX_CHOL))
    with ctx[0], ctx[1], ctx[2]:
        _ = gp(Xc[:1]).mean
        alpha = gp.prediction_strategy.mean_cache.detach().double()   # (n_cond,)

    def loglik_emulated(theta):
        """theta: (31,) on the transformed inference scale; returns log-likelihood in nats."""
        with torch.no_grad():
            xt = torch.as_tensor(theta, dtype=torch.float64)
            xn = ((xt - Xm) / Xs).reshape(1, -1)
            k = covar(xn, Xc).to_dense().reshape(-1)         # (n_cond,) cross-covariance
            mu_std = mean_const + torch.dot(k, alpha)
            return float(mu_std) * y_std + y_mean

    meta = dict(kind="gp", kernel=kernel, sim=sim, rep=rep, n_cond=int(Xc.shape[0]),
                path=path, y_mean=y_mean, y_std=y_std,
                submodule=str(ck.get("submodule_commit")))
    return loglik_emulated, meta


def build_nn_wrapper(sim, rep, model_dir):
    """NN tuned ensemble: mean over the 5 members (reconstruct_members); standardises
    input, inverts target scaling. no predictive variance."""
    path = f"{model_dir}/nn_tuned_sim{sim}_rep{rep}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    members = C.reconstruct_members(ck, device="cpu")          # 5 MLPParam, eval mode
    Xm = np.asarray(ck["X_mean"], np.float32); Xs = np.asarray(ck["X_std"], np.float32)
    y_mean = float(ck["y_mean"]); y_std = float(ck["y_std"])

    def loglik_emulated(theta):
        """theta: (31,) transformed inference scale; mean over 5 members, in nats."""
        xn = ((np.asarray(theta, np.float32) - Xm) / Xs).reshape(1, -1)
        xt = torch.from_numpy(xn)
        with torch.no_grad():
            mu_std = torch.stack([m(xt) for m in members], 0).mean(0).item()
        return float(mu_std) * y_std + y_mean

    meta = dict(kind="nn", model="nn_tuned", sim=sim, rep=rep, n_members=len(members),
                path=path, y_mean=y_mean, y_std=y_std,
                submodule=str(ck.get("submodule_commit")), design_seed=int(ck.get("design_seed", -1)))
    return loglik_emulated, meta
