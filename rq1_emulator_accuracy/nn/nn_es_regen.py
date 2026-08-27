"""regenerate NN ensembles under early stopping, on the retrained path's per-rep designs, with
no simulator anywhere.

the only change vs the fixed-epoch retrained ensembles is the training regime
(C.train_with_early_stopping, patience 20); the ES cap (--max-epochs) is the only knob that
varies between regeneration runs, everything else held identical, so the runs differ only in
cap. each cell's train fold is recovered simulator-free from the matching GP checkpoint
(verified bit-identical to the original design), which is what makes the simulator-free
regeneration valid.

each cell writes only its own per-cell JSON to avoid a shared-CSV read-modify-write race
(assemble the summary afterwards with assemble_nn_es_csv.py); cells resume-skip if their
checkpoint exists.
"""
import argparse, json, os, sys, time
import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch

import _nn_ensemble_common as C
import _nn_ensemble_tuned as TUNED
import _nn_ensemble_diversified as DIV

GPDIR = "models_sweep_gp"

SIZES = [500, 1000, 5000, 10000]
REPS = [1, 2, 3, 4, 5]
TYPES = ["tuned", "div"]
GROUPS = [(t, s) for t in TYPES for s in [74, 58, 2]]   # array index -> (type, sim)

# internal ES sub-split seed — documented literal, cell-specific, reproducible.
# independent of the ES cap, so 1500 and 3000 runs use the same sub-split.
ES_SUBSPLIT_SALT = 20260816
def es_subsplit_seed(sim, n, rep):
    return int(ES_SUBSPLIT_SALT + sim * 100000 + n * 10 + rep)


def make_es_kwargs(max_epochs):
    """ES config: only max_epochs varies; patience/min_delta/check_every are the locked recipe."""
    return dict(max_epochs=int(max_epochs), check_every=C.ES_CHECK_EVERY,
                patience=C.ES_PATIENCE, min_delta=C.ES_MIN_DELTA)


def recover_fold(sim, n, rep):
    """return (X_fold_raw, y_fold_raw, prov) — the retrained train fold, from the
    GP checkpoint. simulator-free."""
    path = f"{GPDIR}/gp_rbf_sim{sim}_n{n}_rep{rep}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert int(ck["sim"]) == sim and int(ck["n_train"]) == n and int(ck["rep_offset"]) == rep, \
        f"{path}: metadata mismatch"
    Xstd = np.asarray(ck["X_train_std"], np.float64)
    X = Xstd * np.asarray(ck["X_std"], np.float64) + np.asarray(ck["X_mean"], np.float64)
    y = np.asarray(ck["y_train_std"], np.float64) * float(ck["y_std"]) + float(ck["y_mean"])
    prov = dict(gp_ckpt=path, lhs_seed=int(ck["lhs_seed"]),
                submodule=str(ck.get("submodule_commit")), n_fold=int(Xstd.shape[0]))
    return X.astype(np.float32), y.astype(np.float64), prov


def subsplit(n_fold, sim, n, rep):
    """internal 90/10 sub-split of the recovered fold for early stopping."""
    rng = np.random.RandomState(es_subsplit_seed(sim, n, rep))
    perm = rng.permutation(n_fold)
    n_es = int(round(0.1 * n_fold))
    return perm[n_es:], perm[:n_es]           # idx_fit, idx_es


def make_stats_and_folds(Xr, yr, idx_fit, idx_es):
    Xf, yf = Xr[idx_fit], yr[idx_fit]
    Xe, ye = Xr[idx_es], yr[idx_es]
    stats = C.standardise_fit(Xf, yf)
    X_fit_std = C.standardise_apply(Xf, stats)
    X_es_std = C.standardise_apply(Xe, stats)
    y_fit_std = ((yf - float(stats["y_mean"])) / float(stats["y_std"])).astype(np.float32)
    return stats, X_fit_std, y_fit_std, X_es_std, ye


def train_tuned(Xf_std, yf_std, Xe_std, ye_raw, stats, sim, n, rep, device, es_kwargs, mlp_n_iter=30):
    """mirror nn_learning_curve.train_nn_tuned RNG exactly; ES replaces fixed epochs."""
    rng = np.random.default_rng(C.split_seed(sim, n) + 1000 + rep)
    best_val, best_cfg, trace = float("inf"), {}, []
    for i in range(mlp_n_iter):
        cfg = TUNED.sample_config(rng)
        cand_seed = int(C.split_seed(sim, n) + 100_000 + 1000 * rep + i)
        torch.manual_seed(cand_seed)
        net = C.MLPParam(C.N_PARAMS, cfg["hidden_layers"], dropout=float(cfg["dropout"])).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
        es = C.train_with_early_stopping(net, opt, X_tr_std=Xf_std, y_tr_std=yf_std,
                                         X_val_std=Xe_std, y_val_raw=ye_raw, stats=stats,
                                         device=device, **es_kwargs)
        v = float(es["best_val_nrmse"])
        trace.append(dict(hidden=list(cfg["hidden_layers"]), lr=float(cfg["lr"]),
                          wd=float(cfg["weight_decay"]), dropout=float(cfg["dropout"]),
                          val_nrmse=v, best_epoch=int(es["best_epoch"]),
                          final_epoch=int(es["final_epoch"]), stopped_early=bool(es["stopped_early"])))
        print(f"  cand {i+1:>2}/{mlp_n_iter}: hidden={list(cfg['hidden_layers'])} "
              f"lr={cfg['lr']:.2e} wd={cfg['weight_decay']:.2e} drop={cfg['dropout']:.2f} "
              f"val@best={v:.4f} best_ep={es['best_epoch']} final_ep={es['final_epoch']} "
              f"stopped={es['stopped_early']}", flush=True)
        if v < best_val:
            best_val, best_cfg = v, dict(cfg)

    members, per = [], []
    for s in TUNED.FULL_MEMBER_SEEDS:
        torch.manual_seed(int(s))
        net = C.MLPParam(C.N_PARAMS, best_cfg["hidden_layers"], dropout=float(best_cfg["dropout"])).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=float(best_cfg["lr"]), weight_decay=float(best_cfg["weight_decay"]))
        es = C.train_with_early_stopping(net, opt, X_tr_std=Xf_std, y_tr_std=yf_std,
                                         X_val_std=Xe_std, y_val_raw=ye_raw, stats=stats,
                                         device=device, **es_kwargs)
        members.append(net)
        per.append(dict(seed=int(s), best_val_nrmse=float(es["best_val_nrmse"]),
                        best_epoch=int(es["best_epoch"]), final_epoch=int(es["final_epoch"]),
                        stopped_early=bool(es["stopped_early"])))
        print(f"  member {s}: val@best={es['best_val_nrmse']:.4f} best_ep={es['best_epoch']} "
              f"final_ep={es['final_epoch']} stopped={es['stopped_early']}", flush=True)

    ck = {"member_state_dicts": [m.state_dict() for m in members],
          "hidden_layers": [int(w) for w in best_cfg["hidden_layers"]],
          "dropout": float(best_cfg["dropout"]),
          "lr": float(best_cfg["lr"]), "weight_decay": float(best_cfg["weight_decay"]),
          "member_init_seeds": [int(s) for s in TUNED.FULL_MEMBER_SEEDS],
          "X_mean": stats["X_mean"], "X_std": stats["X_std"],
          "y_mean": stats["y_mean"], "y_std": stats["y_std"],
          "n_params": int(C.N_PARAMS), "target": "log_likelihood",
          "ensemble_kind": "tuned_similar"}
    info = dict(best_config=dict(hidden_layers=[int(w) for w in best_cfg["hidden_layers"]],
                                 lr=float(best_cfg["lr"]), weight_decay=float(best_cfg["weight_decay"]),
                                 dropout=float(best_cfg["dropout"])),
                best_val_nrmse=float(best_val), search_trace=trace, per_member=per)
    return members, ck, info


def train_div(Xf_std, yf_std, Xe_std, ye_raw, stats, device, es_kwargs):
    members, per = [], []
    for k, h, wd, seed in DIV.MEMBERS_FULL:
        net, uf, vn, tt, es = DIV.train_member(
            k=k, hidden_layers=h, wd=wd, init_seed=seed,
            X_tr_std=Xf_std, y_tr_std=yf_std, X_val_std=Xe_std, y_val_raw=ye_raw,
            stats=stats, n_epochs=es_kwargs["max_epochs"], device=device,
            es_kwargs=es_kwargs, return_es_info=True)
        members.append(net)
        per.append(dict(id=int(k), hidden=[int(w) for w in h], weight_decay=float(wd),
                        init_seed=int(seed), unique_bootstrap_frac=float(uf),
                        best_val_nrmse=float(vn), best_epoch=int(es["best_epoch"]),
                        final_epoch=int(es["final_epoch"]), stopped_early=bool(es["stopped_early"])))
    ck = {"member_state_dicts": [m.state_dict() for m in members],
          "member_hidden_layers": [[int(w) for w in h] for _, h, _, _ in DIV.MEMBERS_FULL],
          "member_weight_decay": [float(wd) for _, _, wd, _ in DIV.MEMBERS_FULL],
          "member_init_seeds": [int(s) for _, _, _, s in DIV.MEMBERS_FULL],
          "dropout": float(DIV.DROPOUT),
          "X_mean": stats["X_mean"], "X_std": stats["X_std"],
          "y_mean": stats["y_mean"], "y_std": stats["y_std"],
          "n_params": int(C.N_PARAMS), "target": "log_likelihood",
          "ensemble_kind": "diversified"}
    info = dict(per_member=per)
    return members, ck, info


def ensemble_val_nrmse(members, Xe_std, ye_raw, stats, device):
    with torch.no_grad():
        Xt = torch.tensor(Xe_std, dtype=torch.float32, device=device)
        pred_std = torch.stack([m(Xt) for m in members], 0).mean(0).cpu().numpy()
    pred_raw = pred_std * float(stats["y_std"]) + float(stats["y_mean"])
    rng = float(ye_raw.max() - ye_raw.min())
    return float(np.sqrt(np.mean((ye_raw - pred_raw) ** 2)) / rng)


def run_cell(sim, typ, n, rep, device, max_epochs, models_dir, out_dir):
    tag = f"{typ}_sim{sim}_n{n}_rep{rep}"
    ckpt_path = f"{models_dir}/ensemble_{tag}.pt"
    if os.path.exists(ckpt_path):
        print(f"[skip] {tag} (exists)", flush=True); return
    os.makedirs(models_dir, exist_ok=True); os.makedirs(f"{out_dir}/meta", exist_ok=True)
    es_kwargs = make_es_kwargs(max_epochs)

    Xr, yr, prov = recover_fold(sim, n, rep)
    idx_fit, idx_es = subsplit(prov["n_fold"], sim, n, rep)
    stats, Xf_std, yf_std, Xe_std, ye_raw = make_stats_and_folds(Xr, yr, idx_fit, idx_es)
    print(f"=== {tag}  device={device}  max_epochs={max_epochs}  n_fold={prov['n_fold']}  "
          f"n_fit={len(idx_fit)}  n_es={len(idx_es)}  es_subsplit_seed={es_subsplit_seed(sim,n,rep)} ===", flush=True)

    t0 = time.perf_counter()
    if typ == "tuned":
        members, ck, info = train_tuned(Xf_std, yf_std, Xe_std, ye_raw, stats, sim, n, rep, device, es_kwargs)
    else:
        members, ck, info = train_div(Xf_std, yf_std, Xe_std, ye_raw, stats, device, es_kwargs)
    wall = float(time.perf_counter() - t0)

    ens_nrmse = ensemble_val_nrmse(members, Xe_std, ye_raw, stats, device)
    finals = [m["final_epoch"] for m in info["per_member"]]
    any_cap = any(m["final_epoch"] >= max_epochs for m in info["per_member"])
    n_cap = sum(1 for m in info["per_member"] if m["final_epoch"] >= max_epochs)

    ck.update(sim=int(sim), n_train=int(n), rep=int(rep),
              es_subsplit_seed=es_subsplit_seed(sim, n, rep),
              n_fold=int(prov["n_fold"]), n_fit=int(len(idx_fit)), n_es=int(len(idx_es)),
              gp_ckpt=prov["gp_ckpt"], lhs_seed=prov["lhs_seed"], submodule=prov["submodule"],
              early_stopping_config=es_kwargs, ensemble_val_nrmse=ens_nrmse)
    torch.save(ck, ckpt_path)

    meta = dict(tag=tag, type=typ, sim=int(sim), n_train=int(n), rep=int(rep), device=str(device),
                n_fold=int(prov["n_fold"]), n_fit=int(len(idx_fit)), n_es=int(len(idx_es)),
                es_subsplit_seed=es_subsplit_seed(sim, n, rep),
                gp_ckpt=prov["gp_ckpt"], lhs_seed=prov["lhs_seed"], submodule=prov["submodule"],
                ensemble_val_nrmse=ens_nrmse, total_wall_s=wall,
                n_members_hit_cap=int(n_cap), any_member_hit_cap=bool(any_cap),
                max_final_epoch=int(max(finals)), min_final_epoch=int(min(finals)),
                es_max_epochs=int(max_epochs), **info)
    # only this task's own per-cell JSON (unique path) — no shared-file race.
    with open(f"{out_dir}/meta/{tag}.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[done] {tag}  wall={wall:.1f}s  ens_val_nrmse={ens_nrmse:.4f}  "
          f"members_hit_cap={n_cap}/{len(finals)}  final_epochs={finals}  -> {ckpt_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, choices=[74, 58, 2])
    ap.add_argument("--type", choices=TYPES)
    ap.add_argument("--n", type=int, choices=SIZES)
    ap.add_argument("--rep", type=int, choices=REPS)
    ap.add_argument("--group-index", type=int, help="0..5 -> (type,sim); loops all sizes x reps")
    ap.add_argument("--max-epochs", type=int, default=C.ES_MAX_EPOCHS, help="ES cap (default 1500)")
    ap.add_argument("--models-dir", default="models/nn_es")
    ap.add_argument("--out-dir", default="results/nn_es")
    ap.add_argument("--require-cuda", action="store_true")
    a = ap.parse_args()

    cuda_ok = torch.cuda.is_available()
    if a.require_cuda and not cuda_ok:
        sys.stderr.write("FATAL: --require-cuda but no GPU. Refusing CPU run.\n"); sys.exit(1)
    device = torch.device("cuda" if cuda_ok else "cpu")

    if a.group_index is not None:
        typ, sim = GROUPS[a.group_index]
        print(f"### GROUP {a.group_index}: type={typ} sim={sim}  max_epochs={a.max_epochs}  "
              f"(4 sizes x 5 reps) -> {a.models_dir} ###", flush=True)
        for n in SIZES:
            for rep in REPS:
                run_cell(sim, typ, n, rep, device, a.max_epochs, a.models_dir, a.out_dir)
    else:
        assert a.sim and a.type and a.n and a.rep, "need --sim --type --n --rep or --group-index"
        run_cell(a.sim, a.type, a.n, a.rep, device, a.max_epochs, a.models_dir, a.out_dir)


if __name__ == "__main__":
    main()
