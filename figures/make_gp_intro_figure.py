"""two-panel GP teaching figure for the methods chapter (§6.2), modelled on Rasmussen & Williams
(2006) fig 2.2. panel (a) shows GP prior sample paths with the ±2σ band; panel (b) the posterior
after conditioning on 5 noise-free observations of f(x) = sin(x), the mean interpolating each
point and the band pinching there.

the kernel is ScaleKernel(RBFKernel(ard_num_dims=1)) + ConstantMean(), the 1-D analogue of the
31-D RBF-ARD kernel every emulator GP uses. hyperparameters are not fitted — the figure is
illustrative, so lengthscale and outputscale are fixed and printed in the caption. read-only on
the rest of the repo; runs in seconds on CPU.
"""
from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import gpytorch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# kernel + model — verbatim 1-D analogue of _kernel_lc_sim74.py:157-174.
def make_rbf_kernel(n_dims: int):
    return gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.RBFKernel(ard_num_dims=n_dims)
    )


class GPModel(gpytorch.models.ExactGP):
    """1-D illustrative GP. same scaffold as the project's GPModel
    (_kernel_lc_sim74.py:167-174): ConstantMean + ScaleKernel-wrapped base
    kernel; the only difference is ard_num_dims=1."""

    def __init__(self, train_x, train_y, likelihood, kernel):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = kernel

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


# fixed illustrative hyperparameters (not fitted; printed in caption).
LENGTHSCALE = 1.0
OUTPUTSCALE = 1.0
MEAN_CONST = 0.0
JITTER = 1e-6


def set_hyperparameters(kernel: gpytorch.kernels.ScaleKernel):
    """pin lengthscale, outputscale to the figure's fixed values."""
    kernel.base_kernel.lengthscale = torch.tensor([[LENGTHSCALE]], dtype=torch.float64)
    kernel.outputscale = torch.tensor(OUTPUTSCALE, dtype=torch.float64)


def covariance_matrix(kernel, x: torch.Tensor) -> torch.Tensor:
    """K(x, x) evaluated lazily by gpytorch and returned as a dense tensor."""
    with torch.no_grad():
        K = kernel(x).evaluate()
    return K


# 1-D toy latent function — sin(x). stated in the caption.
def latent_f(x: np.ndarray) -> np.ndarray:
    return np.sin(x)


# posterior closed-form for noise-free conditioning (RW eq. 2.19).
def posterior_noise_free(kernel,
                          x_train: torch.Tensor, y_train: torch.Tensor,
                          x_grid: torch.Tensor, mean_const: float, jitter: float):
    """closed-form noise-free posterior on x_grid given (x_train, y_train).

    posterior_mean(x*) = m(x*) + K(x*, X) [K(X, X) + jitter·I]^{-1} (y_train - m(X))
    posterior_cov(x*, x*) = K(x*, x*) - K(x*, X) [K(X, X) + jitter·I]^{-1} K(X, x*)
    """
    with torch.no_grad():
        K_XX = kernel(x_train).evaluate()
        K_XG = kernel(x_train, x_grid).evaluate()   # n_train × n_grid
        K_GG = kernel(x_grid).evaluate()
    n = x_train.shape[0]
    K_XX = K_XX + jitter * torch.eye(n, dtype=K_XX.dtype)
    L = torch.linalg.cholesky(K_XX)
    alpha = torch.cholesky_solve((y_train - mean_const).unsqueeze(-1), L).squeeze(-1)
    v = torch.cholesky_solve(K_XG, L)
    mean = mean_const + (K_XG.T @ alpha.unsqueeze(-1)).squeeze(-1)
    cov = K_GG - K_XG.T @ v
    cov = 0.5 * (cov + cov.T)  # symmetrise against rounding
    return mean, cov


def sample_from_mvn(mean: torch.Tensor, cov: torch.Tensor,
                    n_samples: int, jitter: float, seed: int) -> np.ndarray:
    """draw n_samples from MVN(mean, cov + jitter·I) using Cholesky."""
    n = mean.shape[0]
    L = torch.linalg.cholesky(cov + jitter * torch.eye(n, dtype=cov.dtype))
    g = torch.Generator().manual_seed(int(seed))
    z = torch.randn(n, n_samples, generator=g, dtype=cov.dtype)
    return (mean.unsqueeze(-1) + L @ z).cpu().numpy().T   # (n_samples, n)


def diag_sd(cov: torch.Tensor) -> np.ndarray:
    return torch.sqrt(torch.clamp(torch.diag(cov), min=0.0)).cpu().numpy()


# main
def main():
    torch.set_default_dtype(torch.float64)

    # grid + kernel (shared between panels).
    x_grid_np = np.linspace(-5.0, 5.0, 200)
    x_grid = torch.tensor(x_grid_np, dtype=torch.float64).unsqueeze(-1)
    kernel = make_rbf_kernel(n_dims=1).double()
    set_hyperparameters(kernel)

    # ── prior ────────────────────────────────────────────────────────────────
    K_grid_prior = covariance_matrix(kernel, x_grid)
    prior_mean = torch.full((x_grid.shape[0],), MEAN_CONST, dtype=torch.float64)
    prior_sd = diag_sd(K_grid_prior)
    prior_samples = sample_from_mvn(prior_mean, K_grid_prior,
                                    n_samples=3, jitter=JITTER, seed=0)

    # ── training points + posterior ──────────────────────────────────────────
    x_train_np = np.array([-4.0, -2.5, -1.0, 1.5, 3.5])
    y_train_np = latent_f(x_train_np)
    x_train = torch.tensor(x_train_np, dtype=torch.float64).unsqueeze(-1)
    y_train = torch.tensor(y_train_np, dtype=torch.float64)

    post_mean, post_cov = posterior_noise_free(
        kernel, x_train, y_train, x_grid, mean_const=MEAN_CONST, jitter=JITTER
    )
    post_sd = diag_sd(post_cov)
    post_samples = sample_from_mvn(post_mean, post_cov,
                                   n_samples=3, jitter=JITTER, seed=1)

    # ── numerical sanity checks before plotting ──────────────────────────────
    prior_sd_at_arbitrary_x = float(prior_sd[100])   # ~ x = 0
    # posterior σ at each training x — eval kernel at training set itself
    post_mean_at_train, post_cov_at_train = posterior_noise_free(
        kernel, x_train, y_train, x_train,
        mean_const=MEAN_CONST, jitter=JITTER
    )
    post_sd_at_train = diag_sd(post_cov_at_train)
    post_mean_err = float(np.max(np.abs(
        post_mean_at_train.cpu().numpy() - y_train_np
    )))
    post_sd_at_train_max = float(np.max(post_sd_at_train))

    sanity = dict(
        prior_sd_at_x0=prior_sd_at_arbitrary_x,
        post_sd_at_train_max=post_sd_at_train_max,
        post_mean_err_at_train=post_mean_err,
    )

    # ── plot ─────────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    band_kwargs = dict(color="0.82", linewidth=0, label=r"$\pm 2\,\mathrm{s.d.}$ band")
    sample_kwargs = dict(linewidth=1.0, alpha=0.95)

    # panel (a) — prior
    ax = axes[0]
    ax.fill_between(x_grid_np,
                    prior_mean.cpu().numpy() - 2 * prior_sd,
                    prior_mean.cpu().numpy() + 2 * prior_sd,
                    **band_kwargs)
    for i, s in enumerate(prior_samples):
        ax.plot(x_grid_np, s, **sample_kwargs)
    ax.plot(x_grid_np, prior_mean.cpu().numpy(), "--", color="black",
            linewidth=0.9, label="prior mean")
    ax.set_title("(a) prior")
    ax.set_xlabel("input, $x$")
    ax.set_ylabel("output, $f(x)$")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-3, 3)
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    # panel (b) — posterior
    ax = axes[1]
    ax.fill_between(x_grid_np,
                    post_mean.cpu().numpy() - 2 * post_sd,
                    post_mean.cpu().numpy() + 2 * post_sd,
                    **band_kwargs)
    for i, s in enumerate(post_samples):
        ax.plot(x_grid_np, s, **sample_kwargs)
    ax.plot(x_grid_np, post_mean.cpu().numpy(), "-", color="black",
            linewidth=1.2, label="posterior mean")
    ax.scatter(x_train_np, y_train_np, s=36, color="black", zorder=5,
               label="observations")
    ax.set_title("(b) posterior")
    ax.set_xlabel("input, $x$")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-3, 3)
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    fig.tight_layout()

    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = f"{out_dir}/gp_intro_prior_posterior.pdf"
    png_path = f"{out_dir}/gp_intro_prior_posterior.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── report ───────────────────────────────────────────────────────────────
    print(f"=== make_gp_intro_figure ===")
    print(f"  kernel        : ScaleKernel(RBFKernel(ard_num_dims=1))")
    print(f"  mean          : ConstantMean = {MEAN_CONST}")
    print(f"  lengthscale   : {LENGTHSCALE}")
    print(f"  outputscale   : {OUTPUTSCALE}")
    print(f"  training pts  : x = {x_train_np.tolist()}")
    print(f"                  y = f(x) = sin(x) = {[round(v, 4) for v in y_train_np]}")
    print()
    print(f"=== sanity checks ===")
    print(f"  (1) prior σ at x≈0                : {sanity['prior_sd_at_x0']:.6f}  "
          f"(expect ≈ 1.000;  band half-width ≈ 2.0)")
    print(f"  (2) max posterior σ at train pts  : {sanity['post_sd_at_train_max']:.3e}  "
          f"(expect < 1e-2)")
    print(f"  (3) max |mean(x_train) - y_train| : {sanity['post_mean_err_at_train']:.3e}  "
          f"(expect < 1e-3)")
    print()
    print(f"=== outputs ===")
    print(f"  {pdf_path}  ({os.path.getsize(pdf_path)} bytes)")
    print(f"  {png_path}  ({os.path.getsize(png_path)} bytes)")


if __name__ == "__main__":
    main()
