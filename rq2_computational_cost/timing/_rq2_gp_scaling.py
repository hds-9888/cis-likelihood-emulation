"""measured GP per-step scaling on the MKL CPU path, to replace the naive cubic-from-n=1000
projection (which scaled per-step overhead as n^3). per-step time = a + b*ntr^3; extrapolate
to ntr=9000 (n=10,000), x900 steps = full fit. single-thread; 20 warm-up steps discarded."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import time
import numpy as np, torch, gpytorch
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except Exception: pass
import _nn_ensemble_common as C

Xraw, y, _ = C.load_pool(74, 10000)
print(f"[threads]={torch.get_num_threads()}  host={os.uname().nodename}", flush=True)


class GPModel(gpytorch.models.ExactGP):
    def __init__(self, x, yv, lik, kernel):
        super().__init__(x, yv, lik); self.mean_module = gpytorch.means.ConstantMean(); self.covar_module = kernel
    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def kern(name, d):
    k = gpytorch.kernels.RBFKernel(ard_num_dims=d) if name == "rbf" else gpytorch.kernels.RQKernel(ard_num_dims=d)
    return gpytorch.kernels.ScaleKernel(k)


def per_step(kernel_name, ntr, warm=20, timed=80):
    Xt, yt = Xraw[:ntr], y[:ntr]
    Xm, Xs = Xt.mean(0), Xt.std(0); Xs[Xs == 0] = 1.0
    Xtr = ((Xt - Xm) / Xs).astype(np.float32); ytr = ((yt - yt.mean()) / (yt.std() or 1)).astype(np.float32)
    torch.manual_seed(0)
    xT, yT = torch.tensor(Xtr), torch.tensor(ytr)
    lik = gpytorch.likelihoods.GaussianLikelihood()
    gp = GPModel(xT, yT, lik, kern(kernel_name, 31))
    opt = torch.optim.Adam(gp.parameters(), lr=0.05)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, gp)
    gp.train(); lik.train()
    for _ in range(warm):
        opt.zero_grad(); (-mll(gp(xT), yT)).backward(); opt.step()
    w0, c0 = time.perf_counter(), time.process_time()
    for _ in range(timed):
        opt.zero_grad(); (-mll(gp(xT), yT)).backward(); opt.step()
    w = time.perf_counter() - w0; c = time.process_time() - c0
    return w / timed, c / w


NTR = [900, 1800, 3600, 5400]
for kn in ["ratquad", "rbf"]:
    ps, cw = [], []
    for ntr in NTR:
        p, r = per_step(kn, ntr)
        ps.append(p); cw.append(r)
        print(f"  {kn:8s} ntr={ntr:5d}: {p*1000:8.1f} ms/step  cpu/wall={r:.2f}", flush=True)
    ps = np.array(ps)
    # fit per_step = a + b*ntr^3
    A = np.vstack([np.ones(len(NTR)), np.array(NTR, float) ** 3]).T
    a, b = np.linalg.lstsq(A, ps, rcond=None)[0]
    ps9000 = a + b * 9000 ** 3
    full = ps9000 * 900
    # also pure-cubic-from-largest anchor
    full_anchor = ps[-1] * (9000 / NTR[-1]) ** 3 * 900
    print(f"  {kn}: per-step model a={a*1000:.1f}ms + b*ntr^3 -> per-step(9000)={ps9000*1000:.0f}ms  "
          f"FULL 900-step fit = {full:.0f}s ({full/3600:.2f}h)   [cubic-from-ntr{NTR[-1]}: {full_anchor:.0f}s/{full_anchor/3600:.2f}h]",
          flush=True)
