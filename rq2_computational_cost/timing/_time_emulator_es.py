"""section 4.4 timing, re-run so the timed NN object is the same one behind the accuracy figures.

the committed time_emulator.py times the fixed-epoch ensembles, which are neither the ensembles
behind figs 4.1/4.2 nor the ES ensembles in models/nn_es3000/. this re-times, on one icelake
core in a single job, the GP deployment path (float32+LOVE), the GP exact-Cholesky scoring path
(float64), the original fixed-epoch NN baseline, and the ES ensembles, so timing and accuracy
describe the same object. it imports time_emulator and reuses its GP machinery unchanged
(byte-for-byte the original code), re-pointing only the NN loader.

the simulator is not re-run; its per-call figure from the original same-method run is carried
through as a labelled constant for the side-by-side. totals are reported at 4,000,000 calls
(one MCMC run), the section-4.4 convention. writes only under results/nn_es3000/timing/.
ES_timing_SMOKE=1 gives a cheap login-node smoke; production uses the defaults.
"""
import os
import socket
import numpy as np
import pandas as pd
import torch

import time_emulator as T          # reuse the original code path verbatim
import _nn_ensemble_common as C

SIM = T.SIM                        # 74
ORIG_SIM_MS = 6.17                 # simulator per-call, original same-method run (not re-measured)
ORIG_SIM_SOURCE = "original sbatch-icelake-1core run (time_emulator.py); not re-measured"
OUTDIR = "results/nn_es3000/timing"
REPS = [1, 2, 3, 4, 5]

SMOKE = os.environ.get("ES_TIMING_SMOKE", "0") == "1"
if SMOKE:
    T.N_TIMED, T.N_WARMUP, T.N_TIMED_SCORING = 8, 3, 3
GP_SIZES = (500, 10000) if SMOKE else (500, 1000, 5000, 10000)


def _arch(ck, members):
    """architecture summary: per-member hidden layers + total trainable params."""
    if "member_hidden_layers" in ck:
        hidden = [list(map(int, h)) for h in ck["member_hidden_layers"]]
    else:
        hidden = [list(map(int, ck["hidden_layers"]))] * len(members)
    total_params = int(sum(p.numel() for m in members for p in m.parameters()))
    return dict(n_members=len(members),
                member_hidden_layers=str(hidden),
                total_params=total_params)


def nn_time(ckpt_path, pts):
    """faithful clone of T.nn_deploy, but for an arbitrary checkpoint path."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    members = C.reconstruct_members(ck, device="cpu")
    Xm = np.asarray(ck["X_mean"], dtype=np.float32)
    Xs = np.asarray(ck["X_std"], dtype=np.float32)

    def call(x):
        xt = torch.tensor(((x - Xm) / Xs).astype(np.float32).reshape(1, -1), dtype=torch.float32)
        with torch.no_grad():
            return torch.stack([m(xt) for m in members], 0).mean(0).item()

    def bcall(Xb):
        xt = torch.tensor(((Xb - Xm) / Xs).astype(np.float32), dtype=torch.float32)
        with torch.no_grad():
            _ = torch.stack([m(xt) for m in members], 0).mean(0).cpu().numpy()

    cold, s = T._seq(call, pts, T.N_TIMED)
    b = T._batch(bcall, pts)
    return dict(n_cond=len(members), cold_ms=cold, **s, **b, **_arch(ck, members))


def main():
    route = os.environ.get("TIMING_ROUTE", "unknown")
    host = socket.gethostname()
    print(f"host={host} route={route} threads={torch.get_num_threads()} smoke={SMOKE} "
          f"N_TIMED={T.N_TIMED} N_WARMUP={T.N_WARMUP} N_TIMED_SCORING={T.N_TIMED_SCORING}", flush=True)
    os.makedirs(OUTDIR, exist_ok=True)

    d = np.load(f"results/stage2_posterior/test_design_sim{SIM}.npz")
    pts = np.ascontiguousarray(d["X"], dtype=np.float64)

    rows = []

    def add(family, path, cfg, wv, n_timed, r):
        row = dict(family=family, path=path, config=cfg, with_variance=wv,
                   route=route, host=host, n_warmup=T.N_WARMUP, n_timed=n_timed, **r)
        # 4e6-call totals from the sequential median (deployment-relevant)
        med = row.get("median_ms", float("nan"))
        row["total_s_4e6"] = med / 1e3 * 4e6
        row["total_h_4e6"] = row["total_s_4e6"] / 3600.0
        rows.append(row)
        print(f"[{path}] {family} {cfg} var={wv}: n_cond={r['n_cond']} "
              f"cold={r['cold_ms']:.1f}ms seq_median={r['median_ms']:.3f}ms "
              f"[{r['p5_ms']:.3f},{r['p95_ms']:.3f}] total@4e6={row['total_h_4e6']:.3f}h", flush=True)

    # GP deployment (identical to original): rbf across sizes, mean-only + mean+var
    for n in GP_SIZES:
        add("GP", "deploy", f"rbf_n{n}_rep1", False, T.N_TIMED, T.gp_deploy("rbf", n, 1, pts, False))
        add("GP", "deploy", f"rbf_n{n}_rep1", True,  T.N_TIMED, T.gp_deploy("rbf", n, 1, pts, True))
    for k in T.KERNELS:
        if k == "rbf":
            continue
        add("GP", "deploy", f"{k}_n10000_rep1", False, T.N_TIMED, T.gp_deploy(k, 10000, 1, pts, False))

    # GP exact-Cholesky / scoring (identical to original): rbf across sizes
    for n in GP_SIZES:
        add("GP", "scoring", f"rbf_n{n}_rep1", False, T.N_TIMED_SCORING,
            T.gp_scoring("rbf", n, 1, pts, False, T.N_TIMED_SCORING))

    # NN: original fixed-epoch (baseline) vs ES ensembles (rep1..5), same core
    for tag in ("tuned", "div"):
        orig = f"models/ensemble_{tag}_sim{SIM}_n10000.pt"
        if os.path.exists(orig):
            add("NN", "deploy", f"orig_{tag}_n10000", False, T.N_TIMED, nn_time(orig, pts))
        else:
            print(f"[warn] original ensemble missing: {orig}", flush=True)
        for rep in REPS:
            es = f"models/nn_es3000/ensemble_{tag}_sim{SIM}_n10000_rep{rep}.pt"
            add("NN", "deploy", f"es_{tag}_n10000_rep{rep}", False, T.N_TIMED, nn_time(es, pts))

    # simulator: carried through, not re-measured
    rows.append(dict(family="SIM", path="simulator", config="logpost", with_variance=False,
                     route=ORIG_SIM_SOURCE, host=host, n_warmup=np.nan, n_timed=np.nan,
                     n_cond=-1, cold_ms=np.nan, mean_ms=ORIG_SIM_MS, median_ms=ORIG_SIM_MS,
                     p5_ms=np.nan, p95_ms=np.nan, std_ms=np.nan,
                     total_s_4e6=ORIG_SIM_MS / 1e3 * 4e6, total_h_4e6=ORIG_SIM_MS / 1e3 * 4e6 / 3600.0))

    df = pd.DataFrame(rows)
    out_csv = f"{OUTDIR}/plotdata_emulator_timing_es{'_SMOKE' if SMOKE else ''}.csv"
    df.to_csv(out_csv, index=False)

    # NN side-by-side summary (original vs ES mean-over-reps), with ratio
    summ = []
    nn = df[df.family == "NN"]
    for tag in ("tuned", "div"):
        o = nn[nn.config == f"orig_{tag}_n10000"]
        e = nn[nn.config.str.startswith(f"es_{tag}_n10000_rep")]
        if len(o) and len(e):
            o_med = float(o.median_ms.iloc[0]); e_med = float(e.median_ms.mean())
            summ.append(dict(
                tag=tag,
                orig_median_ms=o_med, orig_total_h_4e6=o_med / 1e3 * 4e6 / 3600.0,
                orig_total_params=int(o.total_params.iloc[0]),
                es_median_ms_mean=e_med, es_median_ms_min=float(e.median_ms.min()),
                es_median_ms_max=float(e.median_ms.max()),
                es_total_h_4e6_mean=e_med / 1e3 * 4e6 / 3600.0,
                es_total_params_mean=float(e.total_params.mean()),
                ratio_es_over_orig=e_med / o_med if o_med else float("nan")))
    sdf = pd.DataFrame(summ)
    sum_csv = f"{OUTDIR}/nn_es_vs_orig_summary{'_SMOKE' if SMOKE else ''}.csv"
    sdf.to_csv(sum_csv, index=False)

    print(f"\nwrote {out_csv}  ({len(df)} rows)")
    print(f"wrote {sum_csv}  ({len(sdf)} rows)")
    if len(sdf):
        print("\n=== NN original vs ES (median ms/call, total @4e6, params, ratio) ===")
        print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
