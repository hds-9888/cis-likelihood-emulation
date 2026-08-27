"""stage 1 pilot: is a single-thread CPU re-time of the four fits feasible (<4 h each)?

GP: fixed 900 Adam steps at n=500,1000 -> cubic (Cholesky) projection to n=10,000.
tuned ensemble: real search RNG, 2 candidates + 1 winning-config member at n=10,000,
  projected to 30 candidates + 5 members (amendment 2).
diversified: projected from one member as a proxy (heterogeneous archs -> stage 2 runs all 5).
single-threaded; cpu_time/wall reported per fit as the one-thread confirmation.
fit-alone timing only (data load / standardise outside the timed region).
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import sys, time
import numpy as np
import torch
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except Exception: pass
import gpytorch
import _nn_ensemble_common as C
import _nn_ensemble_tuned as T

SIM = 74
SMOKE = "--smoke" in sys.argv
DEV = torch.device("cpu")
print(f"[threads] torch.get_num_threads()={torch.get_num_threads()}  "
      f"interop={torch.get_num_interop_threads()}  OMP={os.environ['OMP_NUM_THREADS']}  "
      f"MKL={os.environ['MKL_NUM_THREADS']}", flush=True)

Xraw, y, names = C.load_pool(SIM, 10000)
print(f"[pool] {Xraw.shape} loaded", flush=True)


# GP: fixed 900 steps, float32
class GPModel(gpytorch.models.ExactGP):
    def __init__(self, x, yv, lik, kernel):
        super().__init__(x, yv, lik)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = kernel

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def make_kernel(name, d):
    k = gpytorch.kernels.RBFKernel(ard_num_dims=d) if name == "rbf" else gpytorch.kernels.RQKernel(ard_num_dims=d)
    return gpytorch.kernels.ScaleKernel(k)


def gp_fit(kernel_name, n):
    ntr = int(round(0.9 * n))
    Xt, yt = Xraw[:ntr], y[:ntr]
    Xm, Xs = Xt.mean(0), Xt.std(0); Xs[Xs == 0] = 1.0
    ym, ys = yt.mean(), (yt.std() or 1.0)
    Xtr = ((Xt - Xm) / Xs).astype(np.float32); ytr = ((yt - ym) / ys).astype(np.float32)
    niter = 20 if SMOKE else 900
    torch.manual_seed(0)
    xT, yT = torch.tensor(Xtr), torch.tensor(ytr)
    lik = gpytorch.likelihoods.GaussianLikelihood()
    gp = GPModel(xT, yT, lik, make_kernel(kernel_name, 31))
    opt = torch.optim.Adam(gp.parameters(), lr=0.05)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, gp)
    gp.train(); lik.train()
    w0, c0 = time.perf_counter(), time.process_time()
    for _ in range(niter):
        opt.zero_grad(); loss = -mll(gp(xT), yT); loss.backward(); opt.step()
    w, c = time.perf_counter() - w0, time.process_time() - c0
    return dict(kernel=kernel_name, n=n, ntr=ntr, niter=niter, wall=w, cpu=c, cw=c / w)


# tuned ensemble pilot
idx_tr, idx_val = C.make_split(10000, SIM, 10000)
stats = C.standardise_fit(Xraw[idx_tr], y[idx_tr])
Xtr_std = C.standardise_apply(Xraw[idx_tr], stats)
Xval_std = C.standardise_apply(Xraw[idx_val], stats)
ytr_std = ((y[idx_tr] - float(stats["y_mean"])) / float(stats["y_std"])).astype(np.float32)
yval_raw = y[idx_val]
MAXEP = 60 if SMOKE else C.ES_MAX_EPOCHS


def nn_fit(cfg, seed):
    torch.manual_seed(int(seed))
    net = C.MLPParam(31, tuple(cfg["hidden_layers"]), dropout=float(cfg["dropout"])).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    w0, c0 = time.perf_counter(), time.process_time()
    res = C.train_with_early_stopping(net, opt, Xtr_std, ytr_std, Xval_std, yval_raw, stats,
                                      max_epochs=MAXEP, check_every=C.ES_CHECK_EVERY,
                                      patience=C.ES_PATIENCE, min_delta=C.ES_MIN_DELTA, device=DEV)
    w, c = time.perf_counter() - w0, time.process_time() - c0
    return res, w, c


def main():
    print("\n===== GP fixed-900-step fits (single thread) =====", flush=True)
    gp_rows = []
    for kn in ["ratquad", "rbf"]:
        for n in [500, 1000]:
            r = gp_fit(kn, n)
            gp_rows.append(r)
            print(f"  GP {kn:8s} n={n:5d} (ntr={r['ntr']}): wall={r['wall']:.2f}s "
                  f"cpu/wall={r['cw']:.2f}  ({r['niter']} steps)", flush=True)
    # cubic projection to n=10000 (train fold 9000) from the n=1000 point
    print("\n  cubic (Cholesky O(n^3)) projection to n=10000, ntr=9000:", flush=True)
    gp_proj = {}
    for kn in ["ratquad", "rbf"]:
        t500 = next(r for r in gp_rows if r["kernel"] == kn and r["n"] == 500)["wall"]
        t1000 = next(r for r in gp_rows if r["kernel"] == kn and r["n"] == 1000)["wall"]
        p_emp = np.log(t1000 / t500) / np.log(900 / 450)                 # empirical exponent
        proj = t1000 * (9000 / 900) ** 3                                 # cubic from n=1000
        proj500 = t500 * (9000 / 450) ** 3
        gp_proj[kn] = proj
        print(f"    {kn:8s}: t(450)={t500:.2f}s t(900)={t1000:.2f}s  empirical exponent={p_emp:.2f}  "
              f"-> cubic-from-1000={proj:.0f}s ({proj/3600:.2f}h)  [cubic-from-500={proj500:.0f}s]", flush=True)

    print("\n===== tuned ensemble at n=10000: 2 search candidates + 1 member =====", flush=True)
    rng = np.random.default_rng(C.split_seed(SIM, 10000) + 1000)
    cand_times = []
    for i in range(2 if not SMOKE else 2):
        cfg = T.sample_config(rng)
        res, w, c = nn_fit(cfg, seed=0)
        cand_times.append(w)
        print(f"  cand {i+1}: hidden={cfg['hidden_layers']} lr={cfg['lr']:.2e} wd={cfg['weight_decay']:.2e} "
              f"dropout={cfg['dropout']}  val_NRMSE={res['best_val_nrmse']:.4f} "
              f"best_epoch={res['best_epoch']} final={res.get('final_epoch','?')} "
              f"stopped_early={res.get('stopped_early')}  wall={w:.1f}s cpu/wall={c/w:.2f}", flush=True)
    win = dict(hidden_layers=(128, 128, 128), lr=1.24e-3, weight_decay=1.98e-4, dropout=0.2)
    res_m, wm, cm = nn_fit(win, seed=3000)
    print(f"  member (winning cfg {win['hidden_layers']}, seed 3000): val_NRMSE={res_m['best_val_nrmse']:.4f} "
          f"best_epoch={res_m['best_epoch']} final={res_m.get('final_epoch','?')} "
          f"stopped_early={res_m.get('stopped_early')}  wall={wm:.1f}s cpu/wall={cm/wm:.2f}", flush=True)

    mean_cand = float(np.mean(cand_times))
    tuned_search = 30 * mean_cand
    tuned_final = 5 * wm
    tuned_total = tuned_search + tuned_final
    div_proj = 5 * wm
    print("\n  projection arithmetic (amendment 2):", flush=True)
    print(f"    tuned search  = 30 x mean_candidate({mean_cand:.1f}s) = {tuned_search:.0f}s", flush=True)
    print(f"    tuned final   =  5 x member({wm:.1f}s)               = {tuned_final:.0f}s", flush=True)
    print(f"    tuned TOTAL   = {tuned_total:.0f}s ({tuned_total/3600:.2f}h)   [GPU fit-alone 77.2s]", flush=True)
    print(f"    diversified   =  5 x member (proxy; archs differ)    = {div_proj:.0f}s "
          f"({div_proj/3600:.2f}h)  [GPU fit-alone 12.8s]", flush=True)

    print("\n===== FEASIBILITY (4 h = 14400 s per configuration) =====", flush=True)
    verdict = {"GP ratquad": gp_proj["ratquad"], "GP rbf": gp_proj["rbf"],
               "NN tuned": tuned_total, "NN diversified": div_proj}
    for k, v in verdict.items():
        print(f"  {k:16s} projected {v:8.0f}s ({v/3600:.2f}h)  "
              f"{'OK (<4h)' if v < 14400 else '*** EXCEEDS 4h — STOP ***'}", flush=True)


if __name__ == "__main__":
    main()
