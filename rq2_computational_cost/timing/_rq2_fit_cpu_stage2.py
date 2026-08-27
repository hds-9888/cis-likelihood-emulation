"""stage 2: re-time the four emulator fits on CPU, fit-alone, and check equivalence to the
GPU fits. --mode {gp_ratquad,gp_rbf,nn_tuned,nn_div}  --threads N (1 = additive single-thread).

timed region = the fit loop only (900 Adam steps for GP; 30-candidate search + 5-member final
for tuned; 5-member for diversified). data load / standardise / design-gen / serialisation are
outside it. cpu_time/wall reported as the single-thread evidence; peak RSS via getrusage.
writes results/reference_null_floor/stage2_fit_{mode}_t{threads}.json. touches no emulator on disk.
"""
import os, sys, json, time, resource, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["gp_ratquad", "gp_rbf", "gp_matern52",
                "gp_matern32", "gp_matern12", "nn_tuned", "nn_div"])
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--sim", type=int, default=74)
ap.add_argument("--smoke", action="store_true")
ARGS = ap.parse_args()

_t = str(ARGS.threads)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = _t
import numpy as np
import torch
torch.set_num_threads(ARGS.threads)
try: torch.set_num_interop_threads(1)
except Exception: pass
import gpytorch
import _nn_ensemble_common as C
import _nn_ensemble_tuned as T

OUT = "results/reference_null_floor"
SIM = ARGS.sim
GPU_FIT_ALONE = {"gp_ratquad": 43.67, "gp_rbf": 37.84, "gp_matern52": 45.43, "gp_matern32": 42.35,
                 "gp_matern12": 40.04, "nn_tuned": 77.2, "nn_div": 12.8}
GPU_MEMBER_VAL = [0.0088, 0.0081, 0.0093, 0.0082, 0.0092]          # tuned sim74, seeds 3000-3004
GPU_DIV_VAL = [0.0127, 0.0104, 0.0109, 0.0102, 0.0114]             # div sim74, members 0-4
GPU_WINNER = dict(idx=17, hidden=[128, 128, 128], lr=1.24e-3, wd=1.98e-4, dropout=0.2, val=0.0083)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # KB->MB on Linux


class GPModel(gpytorch.models.ExactGP):
    def __init__(self, x, yv, lik, kernel):
        super().__init__(x, yv, lik); self.mean_module = gpytorch.means.ConstantMean(); self.covar_module = kernel
    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def gp_run(kernel_name):
    rep = 1
    ck = torch.load(f"models_sweep_gp/gp_{kernel_name}_sim{SIM}_n10000_rep{rep}.pt",
                    map_location="cpu", weights_only=False)
    Xstd = torch.tensor(np.asarray(ck["X_train_std"]), dtype=torch.float32)
    ystd = torch.tensor(np.asarray(ck["y_train_std"]), dtype=torch.float32)
    niter = 20 if ARGS.smoke else int(ck["n_iter"])                # 900
    if kernel_name == "rbf":        k = gpytorch.kernels.RBFKernel(ard_num_dims=31)
    elif kernel_name == "ratquad":  k = gpytorch.kernels.RQKernel(ard_num_dims=31)
    elif kernel_name == "matern52": k = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=31)
    elif kernel_name == "matern32": k = gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=31)
    elif kernel_name == "matern12": k = gpytorch.kernels.MaternKernel(nu=0.5, ard_num_dims=31)
    else: raise ValueError(kernel_name)
    torch.manual_seed(0)
    lik = gpytorch.likelihoods.GaussianLikelihood()
    gp = GPModel(Xstd, ystd, lik, gpytorch.kernels.ScaleKernel(k))
    opt = torch.optim.Adam(gp.parameters(), lr=0.05)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, gp)
    gp.train(); lik.train()
    w0, c0 = time.perf_counter(), time.process_time()
    for _ in range(niter):
        opt.zero_grad(); loss = -mll(gp(Xstd), ystd); loss.backward(); opt.step()
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    # equivalence: raw hyperparameters vs GPU state_dict
    gsd, csd = ck["gp_state_dict"], gp.state_dict()
    keys = ["covar_module.base_kernel.raw_lengthscale", "covar_module.raw_outputscale",
            "likelihood.noise_covar.raw_noise"] + (["covar_module.base_kernel.raw_alpha"] if kernel_name == "ratquad" else [])
    eq = {}
    for kk in keys:
        a = csd[kk].detach().cpu().numpy().ravel(); b = np.asarray(gsd[kk]).ravel()
        eq[kk.split(".")[-1]] = float(np.max(np.abs(a - b) / (np.abs(b) + 1e-12)))
    return dict(wall=wall, cpu=cpu, cw=cpu / wall, niter=niter, peak_mb=peak_mb(),
                equiv_max_rel=max(eq.values()), equiv_detail=eq, gpu_fit_alone=GPU_FIT_ALONE[ARGS.mode])


def nn_setup():
    Xraw, y, _ = C.load_pool(SIM, 10000)
    idx_tr, idx_val = C.make_split(10000, SIM, 10000)
    stats = C.standardise_fit(Xraw[idx_tr], y[idx_tr])
    Xtr = C.standardise_apply(Xraw[idx_tr], stats); Xval = C.standardise_apply(Xraw[idx_val], stats)
    ytr = ((y[idx_tr] - float(stats["y_mean"])) / float(stats["y_std"])).astype(np.float32)
    yval = y[idx_val]
    return Xtr, ytr, Xval, yval, stats


def es(net, opt, Xtr, ytr, Xval, yval, stats):
    mx = 60 if ARGS.smoke else C.ES_MAX_EPOCHS
    return C.train_with_early_stopping(net, opt, X_tr_std=Xtr, y_tr_std=ytr, X_val_std=Xval,
                                       y_val_raw=yval, stats=stats, max_epochs=mx,
                                       check_every=C.ES_CHECK_EVERY, patience=C.ES_PATIENCE,
                                       min_delta=C.ES_MIN_DELTA, device=torch.device("cpu"))


def nn_tuned_run():
    Xtr, ytr, Xval, yval, stats = nn_setup()
    ncand = 3 if ARGS.smoke else 30
    seeds = [3000, 3001] if ARGS.smoke else [3000, 3001, 3002, 3003, 3004]
    rng = np.random.default_rng(C.split_seed(SIM, 10000) + 1000)
    w0, c0 = time.perf_counter(), time.process_time()
    trace = []
    for i in range(ncand):
        cfg = T.sample_config(rng)
        torch.manual_seed(int(C.split_seed(SIM, 10000) + 100_000 + i))
        net = C.MLPParam(31, cfg["hidden_layers"], dropout=float(cfg["dropout"]))
        opt = torch.optim.Adam(net.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
        r = es(net, opt, Xtr, ytr, Xval, yval, stats)
        trace.append((float(r["best_val_nrmse"]), list(cfg["hidden_layers"]), float(cfg["lr"]),
                      float(cfg["weight_decay"]), float(cfg["dropout"]), int(r["best_epoch"]), bool(r["stopped_early"])))
    win_i = int(np.argmin([t[0] for t in trace]))
    win = trace[win_i]
    members = []
    for s in seeds:
        torch.manual_seed(int(s))
        net = C.MLPParam(31, tuple(win[1]), dropout=win[4])
        opt = torch.optim.Adam(net.parameters(), lr=win[2], weight_decay=win[3])
        r = es(net, opt, Xtr, ytr, Xval, yval, stats)
        members.append(dict(seed=s, val=float(r["best_val_nrmse"]), best_epoch=int(r["best_epoch"]),
                            final_epoch=int(r["final_epoch"]), stopped_early=bool(r["stopped_early"])))
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    return dict(wall=wall, cpu=cpu, cw=cpu / wall, peak_mb=peak_mb(), gpu_fit_alone=GPU_FIT_ALONE["nn_tuned"],
                winner_idx_1based=win_i + 1, winner_hidden=win[1], winner_lr=win[2], winner_wd=win[3],
                winner_dropout=win[4], winner_val=win[0], gpu_winner=GPU_WINNER,
                same_candidate_wins=bool(win_i + 1 == GPU_WINNER["idx"] and win[1] == GPU_WINNER["hidden"]),
                members=members, gpu_member_val=GPU_MEMBER_VAL,
                member_val_maxdiff=float(np.max([abs(m["val"] - g) for m, g in zip(members, GPU_MEMBER_VAL)])))


def nn_div_run():
    import _nn_ensemble_diversified as D
    Xtr, ytr, Xval, yval, stats = nn_setup()
    members_cfg = D.MEMBERS_FULL[:2] if ARGS.smoke else list(D.MEMBERS_FULL)
    w0, c0 = time.perf_counter(), time.process_time()
    members = []
    for (mid, hidden, wd, init_seed) in members_cfg:
        rng = np.random.default_rng(int(init_seed))
        boot = rng.choice(len(Xtr), size=len(Xtr), replace=True)
        torch.manual_seed(int(init_seed))
        net = C.MLPParam(31, tuple(hidden), dropout=D.DROPOUT)
        opt = torch.optim.Adam(net.parameters(), lr=D.LR, weight_decay=float(wd))
        r = es(net, opt, Xtr[boot], ytr[boot], Xval, yval, stats)
        members.append(dict(member=mid, hidden=list(hidden), val=float(r["best_val_nrmse"]),
                            best_epoch=int(r["best_epoch"]), final_epoch=int(r["final_epoch"]),
                            stopped_early=bool(r["stopped_early"])))
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    return dict(wall=wall, cpu=cpu, cw=cpu / wall, peak_mb=peak_mb(), gpu_fit_alone=GPU_FIT_ALONE["nn_div"],
                members=members, gpu_member_val=GPU_DIV_VAL,
                member_val_maxdiff=float(np.max([abs(m["val"] - g) for m, g in zip(members, GPU_DIV_VAL)])))


def main():
    print(f"[mode={ARGS.mode} threads={ARGS.threads}] torch.get_num_threads()={torch.get_num_threads()} "
          f"host={os.uname().nodename}", flush=True)
    if ARGS.mode.startswith("gp"):
        res = gp_run(ARGS.mode[3:])
    elif ARGS.mode == "nn_tuned":
        res = nn_tuned_run()
    else:
        res = nn_div_run()
    res["mode"] = ARGS.mode; res["threads"] = ARGS.threads; res["sim"] = SIM; res["host"] = os.uname().nodename
    proj = {"gp_ratquad": 7544, "gp_rbf": 4572}.get(ARGS.mode)
    if proj: res["projection_err_pct"] = 100 * (res["wall"] - proj) / proj; res["projected_s"] = proj
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/stage2_fit_{ARGS.mode}_t{ARGS.threads}.json", "w"), indent=2, default=float)
    print(f"  wall={res['wall']:.1f}s cpu/wall={res['cw']:.2f} peak={res['peak_mb']:.0f}MB "
          f"(GPU fit-alone {res['gpu_fit_alone']}s)", flush=True)
    if proj: print(f"  projected {proj}s -> measured {res['wall']:.0f}s ({res['projection_err_pct']:+.0f}%)", flush=True)
    if ARGS.mode.startswith("gp"): print(f"  equiv max rel diff (raw hyperparams) = {res['equiv_max_rel']:.2e}  {res['equiv_detail']}", flush=True)
    if ARGS.mode == "nn_tuned":
        print(f"  winner cand#{res['winner_idx_1based']} {res['winner_hidden']} val={res['winner_val']:.4f} "
              f"(GPU cand#{GPU_WINNER['idx']} {GPU_WINNER['hidden']} val={GPU_WINNER['val']}) same={res['same_candidate_wins']}", flush=True)
        for m, g in zip(res["members"], GPU_MEMBER_VAL):
            print(f"    member {m['seed']}: val={m['val']:.4f} (GPU {g})  epochs {m['best_epoch']}/{m['final_epoch']} es={m['stopped_early']}", flush=True)
    if ARGS.mode == "nn_div":
        for m, g in zip(res["members"], GPU_DIV_VAL):
            print(f"    member {m['member']} {m['hidden']}: val={m['val']:.4f} (GPU {g})  epochs {m['best_epoch']}/{m['final_epoch']} es={m['stopped_early']}", flush=True)
    print(f"  wrote {OUT}/stage2_fit_{ARGS.mode}_t{ARGS.threads}.json", flush=True)


if __name__ == "__main__":
    main()
