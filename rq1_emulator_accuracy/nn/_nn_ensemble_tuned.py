"""tuned-similar NN ensemble (canonical Lakshminarayanan) for sims 74/58/2 — the
standard-done-well counterpart to the diversified ensemble. the two share architecture
family, pool, split, standardisation, target, and per-member epoch budget, so the downstream
diversity / bias / argmax comparison isolates the construction lever.

step 1 random-searches MLP hyperparameters, scored by NRMSE on the 10% held-out fold;
selection never touches set A or set B, which would contaminate the posterior-region
diagnostic. step 2 fits 5 members at the winning config, no bootstrap — diversity is from
init seed alone, the Lakshminarayanan baseline — at a final epoch budget matching the
diversified builder so deployment cost is comparable. the checkpoint round-trips through
C.reconstruct_members in its tuned branch. CLI: --sim {74,58,2} [--smoke].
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
from scipy.stats import loguniform

import _nn_ensemble_common as C

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# constants — search space, budgets, member seeds. smoke shrinks them only.
ALLOWED_SIMS = (74, 58, 2)
N_TRAIN = 10_000
MODELS_DIR = "models"

ARCH_CHOICES = [
    (64, 64),
    (128, 128),
    (256, 256),
    (256, 256, 256),
    (128, 128, 128),
]
DROPOUT_CHOICES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
LR_LO, LR_HI = 1e-4, 3e-3
WD_LO, WD_HI = 1e-6, 1e-3

# full member seed list. smoke uses only the first 2; deliberately distinct from
# the diversified ensemble's 2000-2004 so a run cannot accidentally reuse weights.
FULL_MEMBER_SEEDS = [3000, 3001, 3002, 3003, 3004]


# single training routine. full-batch GD, matching 36's per-member loop.
def train_mlp(
    X_std: np.ndarray,
    y_std: np.ndarray,
    hidden_layers,
    lr: float,
    dropout: float,
    weight_decay: float,
    n_epochs: int,
    seed: int,
    device: torch.device,
) -> torch.nn.Module:
    """train one MLPParam on standardised inputs/targets. returns the eval-mode net.

    inputs are already standardised; this function does not refit stats.
    initialisation is seeded before the net is built so weight draws are
    reproducible. mirrors 36_nn_ensemble_diversified_sim99.py:172-189 except
    for the bootstrap step (removed — the tuned-similar ensemble has no
    per-member resampling).
    """
    torch.manual_seed(int(seed))
    net = C.MLPParam(C.N_PARAMS, hidden_layers, dropout=float(dropout)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    Xt = torch.tensor(X_std, dtype=torch.float32, device=device)
    yt = torch.tensor(y_std, dtype=torch.float32, device=device)

    for _ in range(int(n_epochs)):
        net.train()
        opt.zero_grad()
        loss = ((net(Xt) - yt) ** 2).mean()
        loss.backward()
        opt.step()

    net.eval()
    return net


# NRMSE on raw log-likelihood units, val-fold-relative.
def predict_raw(net: torch.nn.Module, X_std: np.ndarray, stats: dict, device: torch.device) -> np.ndarray:
    """forward pass on standardised X, then de-standardise the scalar output."""
    Xt = torch.tensor(X_std, dtype=torch.float32, device=device)
    with torch.no_grad():
        y_std_units = net(Xt).cpu().numpy()
    return C.destandardise_y(y_std_units, stats)


def nrmse_raw(y_true_raw: np.ndarray, y_pred_raw: np.ndarray) -> float:
    y_range = float(y_true_raw.max() - y_true_raw.min())
    if y_range <= 0.0:
        raise ValueError("val fold y range is non-positive; cannot compute NRMSE")
    rmse = float(np.sqrt(np.mean((y_true_raw - y_pred_raw) ** 2)))
    return rmse / y_range


# sample one search candidate. single rng used for all randomness.
def sample_config(rng: np.random.Generator) -> Dict:
    return {
        "hidden_layers": tuple(ARCH_CHOICES[int(rng.integers(len(ARCH_CHOICES)))]),
        "lr": float(loguniform(LR_LO, LR_HI).rvs(random_state=rng)),
        "weight_decay": float(loguniform(WD_LO, WD_HI).rvs(random_state=rng)),
        "dropout": float(DROPOUT_CHOICES[int(rng.integers(len(DROPOUT_CHOICES)))]),
    }


# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, required=True,
                    help="One of {74, 58, 2}; others rejected.")
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny budget: 2 search candidates, 3 search epochs, "
                         "5 final epochs, 2 members.")
    ap.add_argument("--require-cuda", action="store_true",
                    help="Fail immediately if CUDA is unavailable "
                         "(use in Slurm jobs to avoid silent CPU fallback).")
    args = ap.parse_args()

    if args.sim not in ALLOWED_SIMS:
        raise SystemExit(
            f"--sim must be one of {ALLOWED_SIMS}; got {args.sim}"
        )
    sim = args.sim
    smoke = args.smoke

    mlp_n_iter = 2  if smoke else 30
    final_epochs_smoke = 20      # smoke max_epochs
    es_patience_smoke = 3       # smoke patience
    member_seeds = FULL_MEMBER_SEEDS[:2] if smoke else list(FULL_MEMBER_SEEDS)
    if smoke:
        es_kwargs = dict(max_epochs=final_epochs_smoke,
                         check_every=C.ES_CHECK_EVERY,
                         patience=es_patience_smoke,
                         min_delta=C.ES_MIN_DELTA)
    else:
        es_kwargs = dict(max_epochs=C.ES_MAX_EPOCHS,
                         check_every=C.ES_CHECK_EVERY,
                         patience=C.ES_PATIENCE,
                         min_delta=C.ES_MIN_DELTA)
    # candidates and final members are trained under the same early-stopping
    # protocol (the single es_kwargs dict above). the selected config is the
    # one with the lowest validation NRMSE under that protocol — no
    # "optimal-at-N-epochs vs optimal-at-cap" asymmetry. the candidate fit
    # mirrors the final-fit block below: MLPParam + Adam + C.train_with_early_stopping.

    cuda_ok = torch.cuda.is_available()
    if args.require_cuda and not cuda_ok:
        sys.stderr.write(
            "FATAL: --require-cuda set but torch.cuda.is_available() is False. "
            "No GPU acquired; refusing to run on CPU. Exiting.\n")
        sys.exit(1)
    device = torch.device("cuda" if cuda_ok else "cpu")

    print(f"=== tuned-similar NN ensemble  sim={sim}  smoke={smoke}  "
          f"device={device}  require_cuda={args.require_cuda}  cuda_available={cuda_ok} ===")
    print(f"  search: {mlp_n_iter} candidates, each trained under the shared "
          f"early-stopping protocol (max_epochs {es_kwargs['max_epochs']}, "
          f"patience {es_kwargs['patience']}, check_every {es_kwargs['check_every']}, "
          f"min_delta {es_kwargs['min_delta']})")
    print(f"  final : {len(member_seeds)} members under the same ES protocol; "
          f"seeds {member_seeds}")

    # ─ pool + split (shared module — no redefinition here) ───────────────────
    t0_total = time.perf_counter()
    X_raw, y_raw, param_names = C.load_pool(sim, N_TRAIN)
    idx_train, idx_val = C.make_split(len(X_raw), sim, N_TRAIN)
    print(f"\n  pool: X{X_raw.shape}  y{y_raw.shape}  log_lik range "
          f"[{y_raw.min():.0f}, {y_raw.max():.0f}]")
    print(f"  split seed = {C.split_seed(sim, N_TRAIN)}  "
          f"train/val = {len(idx_train)}/{len(idx_val)}")

    X_train_raw = X_raw[idx_train]
    X_val_raw = X_raw[idx_val]
    y_train_raw = y_raw[idx_train]
    y_val_raw = y_raw[idx_val]

    stats = C.standardise_fit(X_train_raw, y_train_raw)
    X_train_std = C.standardise_apply(X_train_raw, stats)
    X_val_std = C.standardise_apply(X_val_raw, stats)
    y_train_std = ((y_train_raw - float(stats["y_mean"])) / float(stats["y_std"])).astype(np.float32)
    # y_val left in raw units for NRMSE; we de-standardise predictions before scoring.

    # ─ step 1 — random search ───────────────────────────────────────────────
    rng = np.random.default_rng(C.split_seed(sim, N_TRAIN) + 1000)

    best_val_nrmse = float("inf")
    best_config: Dict = {}
    search_trace: List[Dict] = []
    print(f"\n=== STEP 1 — random search ({mlp_n_iter} candidates, shared ES) ===")
    for i in range(mlp_n_iter):
        cfg = sample_config(rng)
        # reproducible per-candidate init: derived from search seed and candidate idx.
        cand_seed = int(C.split_seed(sim, N_TRAIN) + 100_000 + i)
        t0 = time.perf_counter()
        # build net + Adam directly (same recipe as the final-fit block below)
        # so candidates and final members route through one identical training
        # path. seed before the net so the candidate fit is reproducible.
        torch.manual_seed(cand_seed)
        net = C.MLPParam(C.N_PARAMS, cfg["hidden_layers"],
                         dropout=float(cfg["dropout"])).to(device)
        opt = torch.optim.Adam(net.parameters(),
                               lr=float(cfg["lr"]),
                               weight_decay=float(cfg["weight_decay"]))
        es_res = C.train_with_early_stopping(
            net, opt,
            X_tr_std=X_train_std, y_tr_std=y_train_std,
            X_val_std=X_val_std, y_val_raw=y_val_raw,
            stats=stats, device=device, **es_kwargs,
        )
        v_nrmse = float(es_res["best_val_nrmse"])
        dt = time.perf_counter() - t0
        print(f"  cand {i+1:>2}/{mlp_n_iter}: "
              f"hidden={list(cfg['hidden_layers'])}  "
              f"lr={cfg['lr']:.2e}  wd={cfg['weight_decay']:.2e}  "
              f"dropout={cfg['dropout']:.2f}  "
              f"val_NRMSE@best={v_nrmse:.4f}  best_epoch={es_res['best_epoch']}  "
              f"final_epoch={es_res['final_epoch']}  stopped_early={es_res['stopped_early']}  "
              f"t={dt:.1f}s")
        search_trace.append({
            "hidden_layers": list(cfg["hidden_layers"]),
            "lr": float(cfg["lr"]),
            "weight_decay": float(cfg["weight_decay"]),
            "dropout": float(cfg["dropout"]),
            "val_nrmse": v_nrmse,
            "best_epoch": int(es_res["best_epoch"]),
            "final_epoch": int(es_res["final_epoch"]),
            "stopped_early": bool(es_res["stopped_early"]),
        })
        if v_nrmse < best_val_nrmse:
            best_val_nrmse = v_nrmse
            best_config = dict(cfg)

    print(f"\n  winning config: hidden={list(best_config['hidden_layers'])}  "
          f"lr={best_config['lr']:.2e}  wd={best_config['weight_decay']:.2e}  "
          f"dropout={best_config['dropout']:.2f}  "
          f"val_NRMSE={best_val_nrmse:.4f}")

    # ─ step 2 — final fit, 5 members at winning config (early-stopping) ─
    print(f"\n=== STEP 2 — final fit ({len(member_seeds)} members, "
          f"max_epochs={es_kwargs['max_epochs']} patience={es_kwargs['patience']} "
          f"check_every={es_kwargs['check_every']} min_delta={es_kwargs['min_delta']}) ===")
    members: List[torch.nn.Module] = []
    member_times: List[float] = []
    member_best_epochs: List[int] = []
    member_best_val_nrmses: List[float] = []
    member_final_epochs: List[int] = []
    member_stopped_early: List[bool] = []
    for s in member_seeds:
        t0 = time.perf_counter()
        # build net + opt directly (was wrapped by train_mlp before); seed init
        # the same way train_mlp did so the candidate-search vs final-fit
        # initialisation policy stays bit-identical.
        torch.manual_seed(int(s))
        net = C.MLPParam(C.N_PARAMS, best_config["hidden_layers"],
                         dropout=float(best_config["dropout"])).to(device)
        opt = torch.optim.Adam(net.parameters(),
                               lr=float(best_config["lr"]),
                               weight_decay=float(best_config["weight_decay"]))
        es_res = C.train_with_early_stopping(
            net, opt,
            X_tr_std=X_train_std, y_tr_std=y_train_std,
            X_val_std=X_val_std, y_val_raw=y_val_raw,
            stats=stats, device=device, **es_kwargs,
        )
        dt = time.perf_counter() - t0
        member_times.append(dt)
        members.append(net)
        member_best_epochs.append(int(es_res["best_epoch"]))
        member_best_val_nrmses.append(float(es_res["best_val_nrmse"]))
        member_final_epochs.append(int(es_res["final_epoch"]))
        member_stopped_early.append(bool(es_res["stopped_early"]))
        print(f"  member seed={s}: val_NRMSE@best={es_res['best_val_nrmse']:.4f}  "
              f"best_epoch={es_res['best_epoch']}  final_epoch={es_res['final_epoch']}  "
              f"stopped_early={es_res['stopped_early']}  t={dt:.1f}s")

    total_train_time = float(time.perf_counter() - t0_total)
    print(f"\n  total wall: {total_train_time:.1f}s")

    # ─ ensemble val NRMSE (informational) ───────────────────────────────────
    with torch.no_grad():
        Xv_t = torch.tensor(X_val_std, dtype=torch.float32, device=device)
        preds_std = torch.stack([m(Xv_t) for m in members], dim=0).mean(dim=0).cpu().numpy()
    ensemble_pred_raw = C.destandardise_y(preds_std, stats)
    ensemble_val_nrmse = nrmse_raw(y_val_raw, ensemble_pred_raw)
    print(f"  ensemble mean val_NRMSE: {ensemble_val_nrmse:.4f}")

    # ─ save checkpoint ──────────────────────────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)
    ckpt_path = f"{MODELS_DIR}/ensemble_tuned_sim{sim}_n{N_TRAIN}.pt"
    meta_path = f"{MODELS_DIR}/ensemble_tuned_sim{sim}_n{N_TRAIN}_meta.json"

    checkpoint = {
        "member_state_dicts": [m.state_dict() for m in members],
        "hidden_layers": list(best_config["hidden_layers"]),
        "dropout": float(best_config["dropout"]),
        "lr": float(best_config["lr"]),
        "weight_decay": float(best_config["weight_decay"]),
        "member_init_seeds": [int(s) for s in member_seeds],
        "X_mean": stats["X_mean"],
        "X_std": stats["X_std"],
        "y_mean": stats["y_mean"],
        "y_std": stats["y_std"],
        "n_params": int(C.N_PARAMS),
        "target": "log_likelihood",
        "ensemble_kind": "tuned_similar",
        "diversity_levers": ["init_seed_per_member"],
        "search_space": {
            "hidden_layers": [list(h) for h in ARCH_CHOICES],
            "lr": [LR_LO, LR_HI],
            "weight_decay": [WD_LO, WD_HI],
            "dropout": list(DROPOUT_CHOICES),
            "n_iter": int(mlp_n_iter),
            "final_epochs_max": int(es_kwargs["max_epochs"]),
        },
        "search_trace": search_trace,
        "best_val_nrmse": float(best_val_nrmse),
        "sim": int(sim),
        "n_train": int(N_TRAIN),
    }
    torch.save(checkpoint, ckpt_path)
    print(f"\nSaved checkpoint: {ckpt_path}")

    meta = {
        "sim": int(sim),
        "n_train": int(N_TRAIN),
        "ensemble_kind": "tuned_similar",
        "smoke": bool(smoke),
        "best_config": {
            "hidden_layers": [int(w) for w in best_config["hidden_layers"]],
            "lr": float(best_config["lr"]),
            "weight_decay": float(best_config["weight_decay"]),
            "dropout": float(best_config["dropout"]),
        },
        "best_val_nrmse": float(best_val_nrmse),
        "ensemble_val_nrmse": float(ensemble_val_nrmse),
        "member_init_seeds": [int(s) for s in member_seeds],
        "mlp_n_iter": int(mlp_n_iter),
        "search_used_same_es_as_final": True,
        "per_member_train_time_s": [float(t) for t in member_times],
        # early-stopping policy + per-member outcomes
        "early_stopping_config": {
            "max_epochs": int(es_kwargs["max_epochs"]),
            "check_every": int(es_kwargs["check_every"]),
            "patience": int(es_kwargs["patience"]),
            "min_delta": float(es_kwargs["min_delta"]),
        },
        "per_member_best_epoch": [int(e) for e in member_best_epochs],
        "per_member_best_val_nrmse": [float(v) for v in member_best_val_nrmses],
        "per_member_final_epoch": [int(e) for e in member_final_epochs],
        "per_member_stopped_early": [bool(b) for b in member_stopped_early],
        "total_train_time_s": float(total_train_time),
        "device": str(device),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved meta:       {meta_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
