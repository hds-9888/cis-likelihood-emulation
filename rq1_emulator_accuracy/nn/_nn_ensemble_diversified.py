"""diversified NN ensemble (Wenzel-style) for sims 74/58/2, built on _nn_ensemble_common.

the train/val split comes from C.make_split, not a legacy global-seed permutation: the
diversified and tuned-similar builders must see a byte-identical partition, or every
downstream construction-lever claim would be partly an artefact of different data folds.

diversity comes from three per-member levers: bootstrap resampling, per-member architecture
and weight decay, and per-member init seed. standardisation is fit on the non-bootstrapped
train fold (no leakage). selection never touches set A or set B; this script only trains,
writing a checkpoint that round-trips through C.reconstruct_members in its diversified
branch. CLI: --sim {74,58,2} [--smoke].
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import torch

import _nn_ensemble_common as C

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# constants — members verbatim from script 36; epoch budget verbatim.
ALLOWED_SIMS = (74, 58, 2)
N_TRAIN = 10_000
MODELS_DIR = "models"
DROPOUT = 0.1     # shared, matches script 36's MLPParam call
LR = 1e-3         # shared learning rate

MEMBERS_FULL: List[Tuple[int, Tuple[int, ...], float, int]] = [
    # (id, hidden_layers, weight_decay, init_seed) — architectures follow
    # methods §7 (Zaidi-style); members 0/1 corrected from the sim-99 table
    # (36_nn_ensemble_diversified_sim99.py:150-157).
    (0, (64, 64),         1e-5, 2000),
    (1, (128, 128),       1e-4, 2001),
    (2, (256, 256),       1e-3, 2002),
    (3, (256, 256, 256),  1e-4, 2003),
    (4, (128, 128, 128),  1e-3, 2004),
]


# per-member training — port of 36's train_member onto C.MLPParam.
def train_member(
    k: int,
    hidden_layers: Tuple[int, ...],
    wd: float,
    init_seed: int,
    X_tr_std: np.ndarray,
    y_tr_std: np.ndarray,
    X_val_std: np.ndarray,
    y_val_raw: np.ndarray,
    stats: dict,
    n_epochs: int,
    device: torch.device,
    *,
    es_kwargs: dict | None = None,
    return_es_info: bool = False,
):
    """bootstrap-resample + train one MLP. returns (net, unique_frac, val_nrmse_raw, t)
    by default; if return_es_info=true, additionally returns the early-stopping
    result dict from C.train_with_early_stopping.

    bootstrap and init-seeding are verbatim from
    36_nn_ensemble_diversified_sim99.py:165-189. the inner training loop has
    been replaced by C.train_with_early_stopping so the tuned-similar and
    diversified builders share a single training policy. the n_epochs parameter
    is interpreted as max_epochs only if es_kwargs is none (legacy callers,
    e.g. nn_learning_curve.py); otherwise es_kwargs takes precedence.
    """
    # per-member bootstrap resample (with replacement). verbatim from 36:168-172.
    rng = np.random.default_rng(int(init_seed))
    boot_idx = rng.choice(len(X_tr_std), size=len(X_tr_std), replace=True)
    Xb_std = X_tr_std[boot_idx]
    yb_std = y_tr_std[boot_idx]
    unique_frac = float(np.unique(boot_idx).size / len(boot_idx))

    # seeded weight init. verbatim from 36:173.
    torch.manual_seed(int(init_seed))
    net = C.MLPParam(C.N_PARAMS, hidden_layers, dropout=DROPOUT).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=float(wd))

    # early-stopping training loop.
    # legacy callers that don't pass es_kwargs get an early-stopping run with
    # max_epochs=n_epochs and the shared patience/check_every/min_delta from C.
    if es_kwargs is None:
        effective_kwargs = dict(
            max_epochs=int(n_epochs),
            check_every=C.ES_CHECK_EVERY,
            patience=C.ES_PATIENCE,
            min_delta=C.ES_MIN_DELTA,
        )
    else:
        effective_kwargs = dict(es_kwargs)

    t0 = time.perf_counter()
    es_res = C.train_with_early_stopping(
        net, opt,
        X_tr_std=Xb_std, y_tr_std=yb_std,
        X_val_std=X_val_std, y_val_raw=y_val_raw,
        stats=stats, device=device, **effective_kwargs,
    )
    train_time = float(time.perf_counter() - t0)
    val_nrmse_raw = float(es_res["best_val_nrmse"])

    print(
        f"  member {k}: hidden={list(hidden_layers)}  wd={wd:.0e}  "
        f"unique_boot={unique_frac:.3f}  val_NRMSE@best={val_nrmse_raw:.4f}  "
        f"best_epoch={es_res['best_epoch']}  final_epoch={es_res['final_epoch']}  "
        f"stopped_early={es_res['stopped_early']}  t={train_time:.1f}s"
    )
    if return_es_info:
        return net, unique_frac, val_nrmse_raw, train_time, es_res
    return net, unique_frac, val_nrmse_raw, train_time


# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, required=True,
                    help="One of {74, 58, 2}; others rejected.")
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny: 2 members, 3 epochs each.")
    ap.add_argument("--require-cuda", action="store_true",
                    help="Fail immediately if CUDA is unavailable "
                         "(use in Slurm jobs to avoid silent CPU fallback).")
    args = ap.parse_args()

    if args.sim not in ALLOWED_SIMS:
        raise SystemExit(f"--sim must be one of {ALLOWED_SIMS}; got {args.sim}")
    sim = args.sim
    smoke = args.smoke

    members_config = MEMBERS_FULL[:2] if smoke else list(MEMBERS_FULL)
    # early-stopping config (shared with the tuned-similar builder via C.ES_*).
    # under --smoke we use a tiny cap and tight patience so the smoke completes
    # in seconds; under the production path we defer to C's shared constants.
    if smoke:
        es_kwargs = dict(max_epochs=20, check_every=C.ES_CHECK_EVERY,
                         patience=3, min_delta=C.ES_MIN_DELTA)
    else:
        es_kwargs = dict(max_epochs=C.ES_MAX_EPOCHS,
                         check_every=C.ES_CHECK_EVERY,
                         patience=C.ES_PATIENCE, min_delta=C.ES_MIN_DELTA)

    cuda_ok = torch.cuda.is_available()
    if args.require_cuda and not cuda_ok:
        sys.stderr.write(
            "FATAL: --require-cuda set but torch.cuda.is_available() is False. "
            "No GPU acquired; refusing to run on CPU. Exiting.\n")
        sys.exit(1)
    device = torch.device("cuda" if cuda_ok else "cpu")

    print(f"=== diversified NN ensemble  sim={sim}  smoke={smoke}  "
          f"device={device}  require_cuda={args.require_cuda}  cuda_available={cuda_ok} ===")
    print(f"  {len(members_config)} members | max_epochs={es_kwargs['max_epochs']}  "
          f"patience={es_kwargs['patience']}  check_every={es_kwargs['check_every']}  "
          f"min_delta={es_kwargs['min_delta']}")
    print("  member configurations:")
    for k, h, wd, seed in members_config:
        print(f"    member {k}: hidden={list(h)}  wd={wd:.0e}  init_seed={seed}")

    # ─ pool + split via the shared module (not 36's global-seed permutation) ─
    t0_total = time.perf_counter()
    X_raw, y_raw, _ = C.load_pool(sim, N_TRAIN)
    idx_train, idx_val = C.make_split(len(X_raw), sim, N_TRAIN)
    print(f"\n  pool: X{X_raw.shape}  y{y_raw.shape}  log_lik range "
          f"[{y_raw.min():.0f}, {y_raw.max():.0f}]")
    print(f"  split seed = {C.split_seed(sim, N_TRAIN)} (via C.make_split)  "
          f"train/val = {len(idx_train)}/{len(idx_val)}")

    X_train_raw = X_raw[idx_train]
    X_val_raw = X_raw[idx_val]
    y_train_raw = y_raw[idx_train]
    y_val_raw = y_raw[idx_val]

    # fit standardisation on the non-bootstrapped train fold; apply to both.
    stats = C.standardise_fit(X_train_raw, y_train_raw)
    X_tr_std = C.standardise_apply(X_train_raw, stats)
    X_val_std = C.standardise_apply(X_val_raw, stats)
    y_tr_std = ((y_train_raw - float(stats["y_mean"])) / float(stats["y_std"])).astype(np.float32)
    # y_val left raw — NRMSE is computed in raw units after de-standardising preds.

    # ─ train each member ────────────────────────────────────────────────────
    print(f"\n=== Training {len(members_config)} diversified members ===")
    members: List[torch.nn.Module] = []
    member_unique_fracs: List[float] = []
    member_val_nrmses: List[float] = []
    member_times: List[float] = []
    member_best_epochs: List[int] = []
    member_final_epochs: List[int] = []
    member_stopped_early: List[bool] = []
    for k, h, wd, seed in members_config:
        net, uf, vn, tt, es_res = train_member(
            k=k, hidden_layers=h, wd=wd, init_seed=seed,
            X_tr_std=X_tr_std, y_tr_std=y_tr_std,
            X_val_std=X_val_std, y_val_raw=y_val_raw,
            stats=stats, n_epochs=es_kwargs["max_epochs"], device=device,
            es_kwargs=es_kwargs, return_es_info=True,
        )
        members.append(net)
        member_unique_fracs.append(uf)
        member_val_nrmses.append(vn)
        member_times.append(tt)
        member_best_epochs.append(int(es_res["best_epoch"]))
        member_final_epochs.append(int(es_res["final_epoch"]))
        member_stopped_early.append(bool(es_res["stopped_early"]))

    total_train_time = float(time.perf_counter() - t0_total)
    print(f"\n  total wall: {total_train_time:.1f}s")

    # ensemble-mean val NRMSE (informational).
    with torch.no_grad():
        Xv_t = torch.tensor(X_val_std, dtype=torch.float32, device=device)
        preds_std = torch.stack([m(Xv_t) for m in members], dim=0).mean(dim=0).cpu().numpy()
    ensemble_pred_raw = C.destandardise_y(preds_std, stats)
    y_range = float(y_val_raw.max() - y_val_raw.min())
    ensemble_val_nrmse = float(
        np.sqrt(np.mean((y_val_raw - ensemble_pred_raw) ** 2)) / y_range
    )
    print(f"  ensemble mean val_NRMSE: {ensemble_val_nrmse:.4f}")

    # ─ save ─────────────────────────────────────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)
    ckpt_path = f"{MODELS_DIR}/ensemble_div_sim{sim}_n{N_TRAIN}.pt"
    meta_path = f"{MODELS_DIR}/ensemble_div_sim{sim}_n{N_TRAIN}_meta.json"

    checkpoint = {
        "member_state_dicts": [m.state_dict() for m in members],
        "member_hidden_layers": [[int(w) for w in h] for _, h, _, _ in members_config],
        "member_weight_decay": [float(wd) for _, _, wd, _ in members_config],
        "member_init_seeds": [int(seed) for _, _, _, seed in members_config],
        "dropout": float(DROPOUT),
        "X_mean": stats["X_mean"],
        "X_std": stats["X_std"],
        "y_mean": stats["y_mean"],
        "y_std": stats["y_std"],
        "n_params": int(C.N_PARAMS),
        "target": "log_likelihood",
        "ensemble_kind": "diversified",
        "diversity_levers": [
            "bootstrap_resample_per_member",
            "hyperparameter_variation_per_member",
            "init_seed_per_member",
        ],
        "member_unique_bootstrap_frac": [float(x) for x in member_unique_fracs],
        "member_val_nrmse": [float(x) for x in member_val_nrmses],
        "sim": int(sim),
        "n_train": int(N_TRAIN),
    }
    torch.save(checkpoint, ckpt_path)
    print(f"\nSaved checkpoint: {ckpt_path}")

    meta = {
        "sim": int(sim),
        "n_train": int(N_TRAIN),
        "ensemble_kind": "diversified",
        "smoke": bool(smoke),
        "members": [
            {
                "id": int(k),
                "hidden_layers": [int(w) for w in h],
                "weight_decay": float(wd),
                "init_seed": int(seed),
                "unique_bootstrap_frac": float(member_unique_fracs[i]),
                "val_nrmse": float(member_val_nrmses[i]),
                "train_time_s": float(member_times[i]),
                "best_epoch": int(member_best_epochs[i]),
                "best_val_nrmse": float(member_val_nrmses[i]),
                "final_epoch": int(member_final_epochs[i]),
                "stopped_early": bool(member_stopped_early[i]),
            }
            for i, (k, h, wd, seed) in enumerate(members_config)
        ],
        "shared_hyperparameters": {
            "lr": float(LR),
            "dropout": float(DROPOUT),
            "loss": "MSE_on_standardised_y",
            "bootstrap": "per_member_with_replacement",
        },
        "early_stopping_config": {
            "max_epochs": int(es_kwargs["max_epochs"]),
            "check_every": int(es_kwargs["check_every"]),
            "patience": int(es_kwargs["patience"]),
            "min_delta": float(es_kwargs["min_delta"]),
        },
        "ensemble_val_nrmse": float(ensemble_val_nrmse),
        "total_train_time_s": float(total_train_time),
        "device": str(device),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved meta:       {meta_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
