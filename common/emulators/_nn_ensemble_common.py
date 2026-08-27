"""shared base for the NN-ensemble workstream (sims 74/58/2).

single source of truth for everything the tuned-similar and diversified ensembles must
share for the comparison to be valid:

  - the base MLP module (MLPParam: BN-free, variable depth)
  - training-pool loading (X = 31 canonical params, y = log_likelihood)
  - the 90/10 train/val split (seed = SIM*100 + N_TRAIN)
  - standardisation (fit on the train fold only)
  - a checkpoint -> ensemble reconstruct helper

builders import from here rather than redefining any of it: if MLPParam or the
standardisation drifted between the two ensembles, the six-axis comparison would be
measuring the wrong thing.

conventions:
  - pool CSV target column is 'log_likelihood'.
  - param order is the 31 canonical names pi[0..5], i0, matrix_modifiers, psir,
    beta[0..20], theta, read from the pool header rather than hardcoded, then asserted
    to be length 31.
  - split seed SIM*100 + N_TRAIN.
  - base module MLPParam is BN-free: Linear -> ReLU -> Dropout per hidden layer,
    scalar output.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# canonical parameter names (31). source of truth is the pool header; this list
# is used only to validate order/count, not to define it.
CANONICAL_PARAMS = (
    [f"pi[{i}]" for i in range(6)]
    + ["i0", "matrix_modifiers", "psir"]
    + [f"beta[{i}]" for i in range(21)]
    + ["theta"]
)
assert len(CANONICAL_PARAMS) == 31, "canonical param list is not length 31"

N_PARAMS = 31
TARGET_COL = "log_likelihood"   # pool column; not 'true_loglik' (that is set A/B)
VAL_FRACTION = 0.10


# base module — identical for both ensembles. BN-free, variable depth.
class MLPParam(nn.Module):
    """variable-depth BN-free MLP; hidden_layers is a tuple of widths.

    layer block per hidden width: Linear -> ReLU -> Dropout; scalar output via a final
    Linear(prev, 1) and squeeze(-1). shared with the diversified builder so the two
    ensembles use one architecture family.
    """

    def __init__(self, n_in: int, hidden_layers, dropout: float = 0.1):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# split seed — shared convention.
def split_seed(sim: int, n_train: int) -> int:
    """90/10 split seed."""
    return sim * 100 + n_train


# pool loading + split + standardisation.
def load_pool(sim: int, n_train: int, data_dir: str = "data"):
    """load the LHS training pool for a sim.

    returns (X_raw, y, param_names): X_raw (n, 31) float32, y (n,) float32
    log-likelihood, param_names the validated 31-name list in pool order.
    """
    path = f"{data_dir}/lhs_train_sim{sim}_n{n_train}.csv"
    df = pd.read_csv(path, float_precision="round_trip")

    if TARGET_COL not in df.columns:
        raise KeyError(
            f"{path}: expected target column '{TARGET_COL}' not found. "
            f"Columns present: {list(df.columns)}"
        )

    # param columns = the canonical names, in the order they appear in the file
    param_names = [c for c in df.columns if c in CANONICAL_PARAMS]
    if len(param_names) != N_PARAMS:
        raise ValueError(
            f"{path}: found {len(param_names)} param columns, expected {N_PARAMS}. "
            f"Got: {param_names}"
        )
    if param_names != CANONICAL_PARAMS:
        raise ValueError(
            f"{path}: param column order does not match canonical order.\n"
            f"  file:      {param_names}\n  canonical: {CANONICAL_PARAMS}"
        )

    X_raw = df[param_names].to_numpy(dtype=np.float32)
    y = df[TARGET_COL].to_numpy(dtype=np.float32)
    if not np.isfinite(X_raw).all():
        raise ValueError(f"{path}: non-finite values in parameter columns")
    if not np.isfinite(y).all():
        raise ValueError(f"{path}: non-finite values in target column")
    return X_raw, y, param_names


def make_split(n: int, sim: int, n_train: int):
    """deterministic 90/10 split; returns (idx_train, idx_val) as int arrays.

    seeded by split_seed(sim, n_train) so both ensembles see the same partition.
    """
    rng_seed = split_seed(sim, n_train)
    rng = np.random.default_rng(rng_seed)
    perm = rng.permutation(n)
    n_val = int(n * VAL_FRACTION)
    idx_val = perm[:n_val]
    idx_train = perm[n_val:]
    return idx_train, idx_val


def standardise_fit(X_train: np.ndarray, y_train: np.ndarray):
    """fit standardisation stats on the train fold only.

    returns dict with X_mean, X_std, y_mean, y_std; zero-variance columns floored at 1e-8.
    """
    X_mean = X_train.mean(axis=0)
    X_std = X_train.std(axis=0)
    X_std = np.where(X_std < 1e-8, 1.0, X_std)
    y_mean = float(y_train.mean())
    y_std = float(y_train.std())
    if y_std < 1e-8:
        y_std = 1.0
    return {
        "X_mean": X_mean.astype(np.float32),
        "X_std": X_std.astype(np.float32),
        "y_mean": np.float32(y_mean),
        "y_std": np.float32(y_std),
    }


def standardise_apply(X_raw: np.ndarray, stats: dict) -> np.ndarray:
    return ((X_raw - stats["X_mean"]) / stats["X_std"]).astype(np.float32)


def destandardise_y(y_std_units: np.ndarray, stats: dict) -> np.ndarray:
    return (y_std_units * float(stats["y_std"]) + float(stats["y_mean"]))


# reconstruct an ensemble from a saved checkpoint; architecture inference lives in
# one place, used by the builders' sanity checks and the eval harness.
def reconstruct_members(checkpoint: dict, device="cpu"):
    """rebuild MLPParam members from a checkpoint dict.

    supports both checkpoint shapes:
      - tuned-similar: all members share one architecture ('hidden_layers' + 'dropout').
      - diversified: per-member architectures ('member_hidden_layers', and a scalar
        'dropout' or per-member 'member_dropout').
    'member_state_dicts' is required in both. returns MLPParam modules in eval() mode
    with weights loaded.
    """
    if "member_state_dicts" not in checkpoint:
        raise KeyError("checkpoint missing 'member_state_dicts'")
    state_dicts = checkpoint["member_state_dicts"]
    n_members = len(state_dicts)

    # resolve per-member architectures
    if "member_hidden_layers" in checkpoint:
        hidden_per_member = [tuple(h) for h in checkpoint["member_hidden_layers"]]
        if len(hidden_per_member) != n_members:
            raise ValueError(
                f"member_hidden_layers has {len(hidden_per_member)} entries "
                f"but there are {n_members} member_state_dicts"
            )
    elif "hidden_layers" in checkpoint:
        hidden_per_member = [tuple(checkpoint["hidden_layers"])] * n_members
    else:
        raise KeyError(
            "checkpoint has neither 'member_hidden_layers' nor 'hidden_layers'"
        )

    # resolve per-member dropout; set for faithful forward behaviour if eval ever
    # uses train-mode dropout (layer count does not depend on it here).
    if "member_dropout" in checkpoint:
        dropout_per_member = list(checkpoint["member_dropout"])
    else:
        d = float(checkpoint.get("dropout", 0.1))
        dropout_per_member = [d] * n_members

    n_in = int(checkpoint.get("n_params", N_PARAMS))

    members = []
    for sd, hidden, drp in zip(state_dicts, hidden_per_member, dropout_per_member):
        m = MLPParam(n_in, hidden, dropout=drp).to(device)
        m.load_state_dict(sd)
        m.eval()
        members.append(m)
    return members


def standardisation_from_checkpoint(checkpoint: dict) -> dict:
    """standardisation stats from a checkpoint, in the dict shape
    standardise_apply / destandardise_y expect."""
    for k in ("X_mean", "X_std", "y_mean", "y_std"):
        if k not in checkpoint:
            raise KeyError(f"checkpoint missing standardisation key '{k}'")
    return {
        "X_mean": np.asarray(checkpoint["X_mean"], dtype=np.float32),
        "X_std": np.asarray(checkpoint["X_std"], dtype=np.float32),
        "y_mean": np.float32(checkpoint["y_mean"]),
        "y_std": np.float32(checkpoint["y_std"]),
    }


# early-stopping training policy — shared between the tuned-similar and diversified
# ensemble builders so the two cannot drift in any training-policy knob. the values
# below are judgment calls, not optima:
#   - ES_max_EPOCHS=1500 is a generous cap; the 1200-epoch diagnostic showed the
#     ensemble val curve still falling for sims 74/58 at 1200 with negligible
#     overfitting, so 1500 leaves headroom while bounding wall cost. the cap is the
#     real control in this regime.
#   - ES_check_every=10 keeps per-check overhead small.
#   - ES_PATIENCE=20 checks (200 epochs of non-improvement) is conservative given the
#     slow descent; patience rarely fires before the cap. best-weight restore is the
#     load-bearing behaviour.
#   - ES_MIN_DELTA=0.005 (0.5% relative val-NRMSE improvement) defines an "improvement":
#     small enough to track the late-stage decline, large enough to ignore noise.
# adjust together if revisited.
ES_MAX_EPOCHS = 1500
ES_CHECK_EVERY = 10
ES_PATIENCE = 20
ES_MIN_DELTA = 0.005


def train_with_early_stopping(
    net: nn.Module,
    opt: torch.optim.Optimizer,
    X_tr_std: np.ndarray,
    y_tr_std: np.ndarray,
    X_val_std: np.ndarray,
    y_val_raw: np.ndarray,
    stats: dict,
    *,
    max_epochs: int = ES_MAX_EPOCHS,
    check_every: int = ES_CHECK_EVERY,
    patience: int = ES_PATIENCE,
    min_delta: float = ES_MIN_DELTA,
    device: torch.device,
    return_history: bool = False,
) -> dict:
    """train one MLP with early stopping + best-weight restore.

    full-batch MSE on standardised y (no minibatching); the caller passes already-
    standardised inputs and a stats dict, so this is deterministic for fixed
    net/opt/data. val NRMSE is in raw log-likelihood units, val-fold-relative.
    "improvement" means val < best * (1 - min_delta); after `patience` non-improving
    checks training stops, else it runs to `max_epochs`. on exit the net is restored
    to its best-val weights and set to eval mode.

    returns dict: best_epoch, best_val_nrmse, final_epoch, stopped_early, and (if
    return_history) history = list of (epoch, val_nrmse) at each check.
    """
    Xt = torch.tensor(X_tr_std, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr_std, dtype=torch.float32, device=device)
    Xv = torch.tensor(X_val_std, dtype=torch.float32, device=device)
    y_mean_f = float(stats["y_mean"])
    y_std_f = float(stats["y_std"])
    val_range = float(y_val_raw.max() - y_val_raw.min())
    if val_range <= 0.0:
        raise ValueError("val_range is non-positive; cannot compute NRMSE")

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    stopped_early = False
    final_epoch = 0
    history: list = []

    for e in range(1, int(max_epochs) + 1):
        net.train()
        opt.zero_grad()
        loss = ((net(Xt) - yt) ** 2).mean()
        loss.backward()
        opt.step()
        final_epoch = e

        if e % int(check_every) == 0:
            net.eval()
            with torch.no_grad():
                va_pred_raw = net(Xv).cpu().numpy() * y_std_f + y_mean_f
            v = float(np.sqrt(np.mean((va_pred_raw - y_val_raw) ** 2)) / val_range)
            if return_history:
                history.append((e, v))
            if v < best_val * (1.0 - float(min_delta)):
                best_val = v
                best_epoch = e
                # deep-copy the parameter tensors so subsequent training does not mutate them
                best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= int(patience):
                    stopped_early = True
                    break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    out = dict(
        best_epoch=int(best_epoch),
        best_val_nrmse=float(best_val),
        final_epoch=int(final_epoch),
        stopped_early=bool(stopped_early),
    )
    if return_history:
        out["history"] = history
    return out