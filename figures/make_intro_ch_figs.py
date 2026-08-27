#!/usr/bin/env python3
"""introduction-chapter figures.

figure 1.1 (fig_gp_ard_samples): a single draw from a zero-mean 2-D Gaussian-process prior with a
squared-exponential ARD kernel, at two lengthscale settings, in the classic MATLAB mesh style;
panel (a) isotropic l=(1,1), panel (b) l=(1,3) so it varies faster along x1 than x2.

the mesh is one plot_surface (a single poly3DCollection, so facets are depth-sorted for proper
hidden-line removal) with white opaque faces and per-facet colour-mapped edges — done as one
artist to avoid the two-artist z-ordering problem. the kernel is the project's own ARD
squared-exponential (ScaleKernel(RBFKernel(ard_num_dims=2))), the same one every emulator GP and
the sibling GP figure use.
"""
import os
import numpy as np
import torch
import gpytorch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

# house style, from make_results_ch_figs.py
CM = 1 / 2.54
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                     "pdf.fonttype": 42, "figure.dpi": 100})

# determinism + specification (printed at the end for the caption)
SEED = 61                # illustrative prior draw; chosen for legible anisotropy — panel (a) ~isotropic
                         # (grad ratio ~1.09), panel (b) two ridges along x2 / clear corrugation along x1
                         # (grad ratio ~5.3). recorded + printed at the end.
GRID_LO, GRID_HI = -2.0, 2.0
GRID_N = 55              # fine mesh (55^2 = 3025 -> 3025x3025 Cholesky)
JITTER = 1e-8
SIGMA_F2 = 1.0
ELL_A = (1.0, 1.0)       # panel (a): isotropic
ELL_B = (1.0, 3.0)       # panel (b): faster along x1 (shorter lengthscale)
CMAP = cm.jet            # classic rainbow: blue(min) -> cyan -> green -> yellow -> red(max)
OUTDIR = "figures"
ELEV, AZIM = 30, -60     # default-ish view: x1 -> lower right, x2 -> lower left


def se_ard_cov(X, ell):
    """covariance under the project's ARD squared-exponential kernel."""
    k = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=2)).double()
    k.outputscale = float(SIGMA_F2)
    k.base_kernel.lengthscale = torch.tensor([list(ell)], dtype=torch.float64)  # (1,2) ARD
    with torch.no_grad():
        return k(torch.as_tensor(X, dtype=torch.float64)).to_dense().cpu().numpy()


def sample_prior(X, ell, z):
    """zero-mean GP prior sample f = L @ z, L = chol(K + jitter*I). z shared across panels."""
    K = se_ard_cov(X, ell)
    L = np.linalg.cholesky(K + JITTER * np.eye(K.shape[0]))
    return L @ z


def _mesh_panel(ax, X1, X2, F, ell, norm, vmax, label):
    # per-facet mean height -> edge colour (facet order is row-major, matching plot_surface)
    fh = 0.25 * (F[:-1, :-1] + F[1:, :-1] + F[:-1, 1:] + F[1:, 1:])
    edge_rgba = CMAP(norm(fh)).reshape(-1, 4)
    surf = ax.plot_surface(X1, X2, F, rstride=1, cstride=1, shade=False,
                           linewidth=0.4, antialiased=True)
    surf.set_facecolor((1, 1, 1, 1))          # opaque white faces -> hidden-line removal
    surf.set_edgecolor(edge_rgba)             # thin jet-coloured mesh lines, per facet

    ax.set_xlim(GRID_LO, GRID_HI); ax.set_ylim(GRID_LO, GRID_HI); ax.set_zlim(-vmax, vmax)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2]); ax.set_zticks([-2, 0, 2])
    ax.set_xlabel("input $x_1$", fontsize=9, labelpad=2)
    ax.set_ylabel("input $x_2$", fontsize=9, labelpad=2)
    ax.set_zlabel("output $y$", fontsize=9, labelpad=6)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=ELEV, azim=AZIM)

    # white panes, light-grey grid lines, no heavy bounding box
    for pax in (ax.xaxis, ax.yaxis, ax.zaxis):
        pax.pane.set_facecolor("white"); pax.pane.set_edgecolor("0.9"); pax.pane.set_alpha(1.0)
        pax._axinfo["grid"].update(color="0.85", linewidth=0.5)
    ax.grid(True)
    # panel label centred beneath the panel
    ax.text2D(0.5, -0.06, label, transform=ax.transAxes, ha="center", va="top", fontsize=9)


def main():
    rng = np.random.default_rng(SEED)
    xs = np.linspace(GRID_LO, GRID_HI, GRID_N)
    X1, X2 = np.meshgrid(xs, xs)
    X = np.column_stack([X1.ravel(), X2.ravel()])
    z = rng.standard_normal(X.shape[0])                    # same z for both panels

    fa = sample_prior(X, ELL_A, z).reshape(GRID_N, GRID_N)
    fb = sample_prior(X, ELL_B, z).reshape(GRID_N, GRID_N)
    vmax = float(max(np.abs(fa).max(), np.abs(fb).max()))  # symmetric z-limit shared both panels
    norm = Normalize(vmin=-vmax, vmax=vmax)                # colour by height, blue(min)->red(max)

    fig = plt.figure(figsize=(18 * CM, 8.5 * CM))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    _mesh_panel(ax1, X1, X2, fa, ELL_A, norm, vmax, "(a)")
    _mesh_panel(ax2, X1, X2, fb, ELL_B, norm, vmax, "(b)")
    # reserve margins for the 3-D z-labels ("output y") and the beneath-panel (a)/(b) labels;
    # save without bbox_inches="tight" (which clips 3-D z-labels) so both stay in frame.
    fig.subplots_adjust(left=0.02, right=0.90, bottom=0.10, top=1.0, wspace=0.28)

    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(f"{OUTDIR}/fig_gp_ard_samples.pdf")
    fig.savefig(f"{OUTDIR}/fig_gp_ard_samples.png", dpi=300)
    plt.close(fig)

    g = lambda F: (np.abs(np.diff(F, axis=1)).mean(), np.abs(np.diff(F, axis=0)).mean())
    a1, a2 = g(fa); b1, b2 = g(fb)
    print(f"wrote {OUTDIR}/fig_gp_ard_samples.pdf/.png")
    print(f"SEED = {SEED}")
    print(f"lengthscales:  panel (a) l = {ELL_A}   panel (b) l = {ELL_B}")
    print(f"grid: x1,x2 in [{GRID_LO}, {GRID_HI}], {GRID_N} pts/axis -> {X.shape[0]} points "
          f"({GRID_N}x{GRID_N} = {X.shape[0]}x{X.shape[0]} covariance)")
    print(f"sigma_f^2 = {SIGMA_F2};  jitter = {JITTER};  colormap = jet;  "
          f"symmetric z/colour limit = +/-{vmax:.4f};  view elev={ELEV} azim={AZIM}")
    print(f"anisotropy (mean|grad_x1| / mean|grad_x2|):  panel(a)={a1/a2:.2f} (want ~1)   "
          f"panel(b)={b1/b2:.2f} (want >>1)")


if __name__ == "__main__":
    main()
