"""single-input NN-ensemble teaching figure for the methods chapter — the companion to
make_gp_intro_figure.py's GP figure, with the same setup (5 noise-free observations of
f(x) = sin(x), a plot domain wider than the training span so the fan-out is visible).

the architecture matches the project's NN stack: C.MLPParam with no batch norm, the MLP shared by
the tuned and diversified builders. dropout is 0.0 so that, with eval-mode prediction and no
minibatching, the only source of variation across the 5 members is the init seed — the clean
Lakshminarayanan deep-ensemble UQ story. members are trained independently by full-batch GD, and
X/y are standardised on the train fold (same convention as the production builders).

CLI:
  python make_nn_ensemble_intro_figure.py            # full (5 seeds, 5000 epochs)
  python make_nn_ensemble_intro_figure.py --smoke    # 2 seeds, 500 epochs
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import _nn_ensemble_common as C

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# setup matches make_gp_intro_figure.py
X_TRAIN_RAW = np.array([-4.0, -2.5, -1.0, 1.5, 3.5], dtype=np.float32)
Y_TRAIN_RAW = np.sin(X_TRAIN_RAW).astype(np.float32)
X_GRID_RAW = np.linspace(-6.0, 6.0, 400, dtype=np.float32)
Y_GRID_TRUE = np.sin(X_GRID_RAW)

ARCH = (32, 32)
LR = 1e-2
DROPOUT = 0.0      # off — so eval-mode predictions are deterministic per seed
FULL_SEEDS = [0, 1, 2, 3, 4]
FULL_EPOCHS = 5000


def standardise_1d(arr: np.ndarray) -> tuple:
    mean = float(arr.mean()); std = float(arr.std())
    if std < 1e-8:
        std = 1.0
    return (arr - mean) / std, mean, std


def train_member(x_train_std: np.ndarray, y_train_std: np.ndarray,
                 seed: int, epochs: int, device: torch.device) -> torch.nn.Module:
    """train one MLPParam member on the 5-point standardised fold.

    initialisation is seeded before the net is built so the only source of
    variation across members is the manual_seed value.
    """
    torch.manual_seed(int(seed))
    net = C.MLPParam(n_in=1, hidden_layers=ARCH, dropout=DROPOUT).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Xt = torch.tensor(x_train_std.reshape(-1, 1), dtype=torch.float32, device=device)
    yt = torch.tensor(y_train_std, dtype=torch.float32, device=device)
    for _ in range(int(epochs)):
        net.train()
        opt.zero_grad()
        loss = ((net(Xt) - yt) ** 2).mean()
        loss.backward()
        opt.step()
    net.eval()
    return net


def predict_raw(net: torch.nn.Module, x_grid_std: np.ndarray,
                y_mean: float, y_std: float, device: torch.device) -> np.ndarray:
    Xt = torch.tensor(x_grid_std.reshape(-1, 1), dtype=torch.float32, device=device)
    with torch.no_grad():
        pred_std = net(Xt).cpu().numpy()
    return pred_std * y_std + y_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="2 seeds × 500 epochs (sanity check, fast).")
    ap.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    args = ap.parse_args()

    if args.smoke:
        seeds = FULL_SEEDS[:2]
        epochs = 500
    else:
        seeds = FULL_SEEDS
        epochs = args.epochs

    device = torch.device("cpu")
    print(f"=== NN-ensemble intro figure  seeds={seeds}  epochs={epochs}  "
          f"arch={ARCH}  dropout={DROPOUT}  device={device} ===")

    # ─ standardise on the 5-point train fold ────────────────────────────────
    x_train_std, x_mean, x_std = standardise_1d(X_TRAIN_RAW)
    y_train_std, y_mean, y_std = standardise_1d(Y_TRAIN_RAW)
    x_grid_std = (X_GRID_RAW - x_mean) / x_std
    print(f"  x stats: mean={x_mean:+.4f} std={x_std:.4f}")
    print(f"  y stats: mean={y_mean:+.4f} std={y_std:.4f}")
    print(f"  grid    : {X_GRID_RAW.min():+.2f} .. {X_GRID_RAW.max():+.2f}  "
          f"({len(X_GRID_RAW)} pts)")

    # ─ train members, collect raw-unit predictions on the grid ──────────────
    preds_raw = np.empty((len(seeds), len(X_GRID_RAW)), dtype=np.float64)
    for i, s in enumerate(seeds):
        net = train_member(x_train_std, y_train_std, seed=s,
                           epochs=epochs, device=device)
        # sanity: final train loss in raw units
        pred_train_std = net(torch.tensor(x_train_std.reshape(-1, 1),
                                          dtype=torch.float32, device=device)
                             ).detach().cpu().numpy()
        train_rmse_raw = float(np.sqrt(np.mean(
            ((pred_train_std * y_std + y_mean) - Y_TRAIN_RAW) ** 2)))
        preds_raw[i] = predict_raw(net, x_grid_std, y_mean, y_std, device)
        print(f"  member seed={s}: train RMSE (raw) = {train_rmse_raw:.4f}")

    mean_raw = preds_raw.mean(axis=0)
    std_raw = preds_raw.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean_raw)

    # ─ plot ─────────────────────────────────────────────────────────────────
    # figure made larger so the plot area dominates over the 9-entry legend
    # below it. was (7.0, 3.6); ~36 % wider and ~67 % taller now.
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    # ±2σ band — neutral light grey so it does not collide with member colours
    band = ax.fill_between(
        X_GRID_RAW, mean_raw - 2 * std_raw, mean_raw + 2 * std_raw,
        color="#cccccc", alpha=0.55, edgecolor="none")
    # individual members — matplotlib tab10 first 5 (distinct hues:
    # blue / orange / green / red / purple) so members are visually
    # separable from each other. drawn as dotted lines so they read clearly
    # as individual MLP predictions, distinct from the solid ensemble mean.
    # plotted without labels; the legend uses a multi-coloured proxy below.
    member_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    MEMBER_LS = (0, (1.2, 1.6))   # tight, clearly visible dotted pattern
    for i, _ in enumerate(seeds):
        ax.plot(X_GRID_RAW, preds_raw[i], lw=1.3,
                linestyle=MEMBER_LS,
                color=member_colors[i % len(member_colors)], alpha=0.95)
    # ensemble mean — solid black; thin, since style alone (solid vs dotted)
    # makes it pop against the member lines.
    mean_line, = ax.plot(X_GRID_RAW, mean_raw, lw=1.1, color="black", zorder=4)
    # true f(x) reference — dashed dark grey, distinct from members + mean
    sin_line, = ax.plot(X_GRID_RAW, Y_GRID_TRUE, lw=1.2, color="#444444",
                        linestyle=(0, (5, 3)), alpha=0.9, zorder=3)
    # training points
    train_pts = ax.scatter(X_TRAIN_RAW, Y_TRAIN_RAW, s=44, color="black", zorder=5)
    # shade the training-x span lightly so reader sees fan-out outside it
    ax.axvspan(float(X_TRAIN_RAW.min()), float(X_TRAIN_RAW.max()),
               color="#f0f0f0", alpha=0.55, zorder=0)

    ax.set_xlim(float(X_GRID_RAW.min()), float(X_GRID_RAW.max()))
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title(
        f"Deep ensemble on f(x) = sin x  —  {len(seeds)} MLP{'s' if len(seeds)>1 else ''} "
        f"(MLPParam{list(ARCH)}, no BN, seed-only diversity)")
    ax.grid(True, alpha=0.3)

    # legend outside the plot, beneath the axes. each of the 5 MLPs gets its
    # own dotted-line legend entry in its own colour, so the reader sees five
    # individual dotted lines explicitly listed, not a single merged swatch.
    leg_handles = [band]
    leg_labels = ["ensemble  ±2σ band"]
    for i, c in enumerate(member_colors):
        leg_handles.append(
            Line2D([], [], color=c, lw=1.6, linestyle=MEMBER_LS, alpha=0.95)
        )
        leg_labels.append(f"individual MLP prediction {i + 1}")
    leg_handles += [mean_line, sin_line, train_pts]
    leg_labels  += [
        "ensemble prediction (mean of individual MLP predictions)",
        "true  f(x) = sin x",
        "training observations",
    ]
    ax.legend(
        leg_handles, leg_labels,
        loc="upper center", bbox_to_anchor=(0.5, -0.18),
        ncol=1, frameon=True, fontsize=9, framealpha=0.95,
        handlelength=3.0,  # wider swatch so the dotted pattern reads clearly
    )
    fig.tight_layout()

    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    pdf = f"{out_dir}/nn_ensemble_intro_sin{suffix}.pdf"
    png = f"{out_dir}/nn_ensemble_intro_sin{suffix}.png"
    fig.savefig(pdf, format="pdf", bbox_inches="tight")
    fig.savefig(png, format="png", dpi=200, bbox_inches="tight")
    print(f"\nSaved vector PDF : {pdf}")
    print(f"Saved PNG (200dpi): {png}")

    # ─ sanity numbers printed for the chapter / caption ─────────────────────
    print(f"\n  ensemble member-std at x = ±5: "
          f"left {std_raw[np.argmin(np.abs(X_GRID_RAW + 5.0))]:.3f}  "
          f"right {std_raw[np.argmin(np.abs(X_GRID_RAW - 5.0))]:.3f}")
    in_mask = (X_GRID_RAW >= X_TRAIN_RAW.min()) & (X_GRID_RAW <= X_TRAIN_RAW.max())
    out_mask = ~in_mask
    print(f"  mean member-std INSIDE training span  : {std_raw[in_mask].mean():.3f}")
    print(f"  mean member-std OUTSIDE training span : {std_raw[out_mask].mean():.3f}  "
          f"(should be larger — that's the fan-out)")
    print(f"  max |mean - true sin| INSIDE span     : {np.max(np.abs(mean_raw[in_mask] - Y_GRID_TRUE[in_mask])):.4f}")


if __name__ == "__main__":
    main()
