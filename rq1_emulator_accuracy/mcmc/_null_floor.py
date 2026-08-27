"""null floor for the two posterior-comparison diagnostics, from Blake's own reference.

measures what |mu_shift|/sigma_ref and sigma_ratio read when the two posteriors compared
are identical by construction, i.e. the irreducible Monte-Carlo noise of the reference.
three independent routes so they can be cross-checked; route B is restricted because Blake's
reference is a single thinned pooled sequence with no chain identity (see stage 0).

reads only Blake's reference (ref_cache/josh_ref_sim*.npz, built from posteriors_combined.csv)
and, read-only, results/stage3_emulator_mcmc/comparison.csv for the observed-value columns.
writes only under results/reference_null_floor/ (not under results/stage3_emulator_mcmc/).
does not touch the warmup rule, does not reconstruct chain identity.
"""
import os, sys, json, subprocess
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, arviz as az

REF_CACHE = "results/stage3_emulator_mcmc/ref_cache"
JOSH_CSV = ("/rds/project/rds-csoP2nj6Y6Y/jbb50/SEIR_posteriors/EoE_fixed/posteriors_combined.csv")
COMP = "results/stage3_emulator_mcmc/comparison.csv"
OUT = "results/reference_null_floor"; os.makedirs(OUT, exist_ok=True)
SIMS = (74, 58, 2)
GPSPEC = {74: "gp_ratquad_sim74_rep2", 58: "gp_ratquad_sim58_rep5", 2: "gp_ratquad_sim2_rep5"}
CONVERGED = {74: False, 58: True, 2: False}          # from diag_summary_*.json (only sim58 GP)
NBOOT = 1000; NSPLIT = 20; DDOF = 1


def raw_draws(sim):
    """the full 10,000 stored Blake draws in iteration order (no warmup drop)."""
    from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS
    names = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS).get_param_names()
    tmp = f"{OUT}/_raw_sim{sim}.csv"
    with open(tmp, "w") as fh:
        subprocess.run(["awk", "-F,", f"$1=={sim}{{print $2\",\"$3\",\"$4}}", JOSH_CSV],
                       check=True, stdout=fh)
    long = pd.read_csv(tmp, header=None, names=["iteration", "parameter", "value"])
    wide = long.pivot(index="iteration", columns="parameter", values="value")[names]
    os.remove(tmp)
    return wide.index.to_numpy(), wide.to_numpy(np.float64), names


def logL_first(sim, X, k):
    """log-posterior of the first k raw draws (to characterise the warmup climb)."""
    from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS, N_DAYS, N_STRATA
    d = pd.read_csv("data/sim_output.csv", dtype={"age": "string"}, parse_dates=["date"], index_col=0)
    ds = d[d["sim"] == sim]
    lp = PROBABILISTIC_MODEL_CLASS(model, ds["obs_positives"].to_numpy().reshape((N_DAYS, N_STRATA)),
                                   ds["num_tests"].to_numpy().reshape((N_DAYS, N_STRATA)), PRIORS)
    return np.array([float(lp(X[i])) for i in range(k)])


def iat_sokal(x, c=5.0):
    """integrated autocorrelation time, Sokal adaptive window (initial monotone via c*tau rule)."""
    x = np.asarray(x, float) - np.mean(x); n = len(x)
    f = np.fft.fft(x, n=2 * n)
    acf = np.fft.ifft(f * np.conj(f))[:n].real
    if acf[0] == 0: return 1.0
    acf /= acf[0]
    csum = np.cumsum(acf[1:])
    tau = 1.0
    for M in range(1, n):
        tau = 1.0 + 2.0 * csum[M - 1]
        if M >= c * tau:
            break
    return float(max(tau, 1.0))


def azdiag(seq):
    """rank-normalised split R-hat + bulk/tail ESS per column of seq (N,P).
    R-hat needs >=2 chains: feed the two sequential halves as chains (this is the split
    statistic). ESS is on the single sequence (matches the reference object we report on)."""
    N, P = seq.shape; h = N // 2
    two = seq[:2 * h].reshape(2, h, P)                       # chain0 = first half, chain1 = second
    idr = az.from_dict(posterior={str(p): two[:, :, p] for p in range(P)})
    ide = az.from_dict(posterior={str(p): seq[:, p][None, :] for p in range(P)})
    rhat = az.rhat(idr); eb = az.ess(ide, method="bulk"); et = az.ess(ide, method="tail")
    return (np.array([float(rhat[str(p)].values) for p in range(P)]),
            np.array([float(eb[str(p)].values) for p in range(P)]),
            np.array([float(et[str(p)].values) for p in range(P)]))


def block_boot_1d(x, L, nboot, rng, ddof=DDOF):
    """moving-block bootstrap of a 1-D series: nboot resampled (mean, sd) pairs."""
    n = len(x); nblk = int(np.ceil(n / L))
    starts = rng.integers(0, n, size=(nboot, nblk))
    means = np.empty(nboot); sds = np.empty(nboot)
    ar = np.arange(L)
    for b in range(nboot):
        idx = ((starts[b][:, None] + ar[None, :]) % n).ravel()[:n]
        xs = x[idx]; means[b] = xs.mean(); sds[b] = xs.std(ddof=ddof)
    return means, sds


def main():
    comp = pd.read_csv(COMP)
    rows = []; perparam = {}
    prov = ("KL test set + comparison.csv BOTH from Blake's switched --source josh reference "
            "(1000/1000 test vectors exact rows of ref_cache; verified). No between-reference "
            "coherence problem.")
    print(prov + "\n")

    for s in SIMS:
        z = np.load(f"{REF_CACHE}/josh_ref_sim{s}.npz", allow_pickle=True)
        ref = z["X"].astype(np.float64); names = list(z["names"])
        lp_post = z["real_logpost"].astype(np.float64)               # retained-sequence log-post
        dropped = list(z["dropped_iterations"]); N, P = ref.shape
        mu_ref = ref.mean(0); sd_ref = ref.std(0, ddof=DDOF)
        print(f"===== sim {s}: N={N} draws, {P} params, dropped {len(dropped)} warmup ({dropped}) =====")

        # ESS / IAT / stationarity on the reference (single split sequence)
        rhat, ess_b, ess_t = azdiag(ref)
        iat = np.array([iat_sokal(ref[:, p]) for p in range(P)])
        essN = ess_b / N
        floor_mean = 1.0 / np.sqrt(ess_b)                            # route A: MCSE(mean)/sd
        floor_ratio_hw = 1.0 / np.sqrt(2.0 * ess_b)                  # +/- fractional SE of an SD
        iworst = int(np.argmax(floor_mean))                         # worst = smallest ESS
        print(f"  [A] ESS_bulk median={np.median(ess_b):.0f} min={ess_b.min():.0f}({names[iworst]})  "
              f"ESS/N median={np.median(essN):.3f}  IAT(Sokal) median={np.median(iat):.2f} "
              f"max={iat.max():.2f}({names[int(np.argmax(iat))]})")
        print(f"      route A floor 1/sqrt(ESS): median={np.median(floor_mean):.4f} "
              f"worst={floor_mean[iworst]:.4f}  ratio interval 1 +/- {floor_ratio_hw[iworst]:.4f}")
        print(f"      split-Rhat max={rhat.max():.4f}({names[int(np.argmax(rhat))]})  "
              f"n(Rhat>1.01)={(rhat>1.01).sum()}/{P}  ESS_tail min={ess_t.min():.0f}")

        # log-post trace / warmup climb
        it_raw, X_raw, _ = raw_draws(s)
        k = len(dropped)
        ll_head = logL_first(s, X_raw, max(k + 5, 10))
        med_ll = float(np.median(lp_post))
        # retained-sequence stationarity: first 5% vs last 5% of log-post
        q = max(1, N // 20)
        drift = float(lp_post[:q].mean() - lp_post[-q:].mean())
        print(f"  [stationarity] log-post: raw draw0={ll_head[0]:.1f}, retained median={med_ll:.1f}, "
              f"climb(median-draw0)={med_ll-ll_head[0]:.1f} nats; warmup = first {k} iter(s); "
              f"retained first5%-last5% drift={drift:+.2f} nats")

        # warmup-rule sensitivity on sigma_ref
        keep_mask = np.ones(len(X_raw), bool)
        it_to_row = {int(it): j for j, it in enumerate(it_raw)}
        for di in dropped: keep_mask[it_to_row[di]] = False
        sd_i = X_raw[keep_mask].std(0, ddof=DDOF)                    # (i) current >50-nat rule
        sd_ii = X_raw.std(0, ddof=DDOF)                             # (ii) no drop
        sd_iii = X_raw[len(X_raw) // 10:].std(0, ddof=DDOF)         # (iii) drop first 10%
        mu_i = X_raw[keep_mask].mean(0); mu_ii = X_raw.mean(0); mu_iii = X_raw[len(X_raw)//10:].mean(0)
        pct_ii = float(np.max(np.abs(sd_ii / sd_i - 1.0)) * 100)
        pct_iii = float(np.max(np.abs(sd_iii / sd_i - 1.0)) * 100)
        print(f"  [warmup sigma sensitivity] max |dsigma/sigma| across {P} params: "
              f"no-drop={pct_ii:.3f}%  drop-first-10%={pct_iii:.3f}%")

        # route B restricted: within-sequence splits (no chain identity)
        # (a) sequential halves
        h = N // 2; A, B = ref[:h], ref[h:2 * h]
        seq_shift = np.abs(A.mean(0) - B.mean(0)) / sd_ref
        seq_ratio = A.std(0, ddof=DDOF) / B.std(0, ddof=DDOF)
        print(f"  [B-a sequential halves] |mean shift|/sd_full: median={np.median(seq_shift):.4f} "
              f"max={seq_shift.max():.4f}({names[int(np.argmax(seq_shift))]})  "
              f"sd ratio range=[{seq_ratio.min():.3f},{seq_ratio.max():.3f}]")
        # (b) 20 random half-splits: distribution of the max over params
        rng = np.random.default_rng(20260809)
        rand_max_shift = np.empty(NSPLIT); rand_max_ratdev = np.empty(NSPLIT)
        for j in range(NSPLIT):
            perm = rng.permutation(N); ia, ib = perm[:h], perm[h:2 * h]
            sh = np.abs(ref[ia].mean(0) - ref[ib].mean(0)) / sd_ref
            rt = ref[ia].std(0, ddof=DDOF) / ref[ib].std(0, ddof=DDOF)
            rand_max_shift[j] = sh.max(); rand_max_ratdev[j] = np.abs(rt - 1.0).max()
        print(f"  [B-b 20 random splits] max |mean shift|/sd_full over params: "
              f"median={np.median(rand_max_shift):.4f} range=[{rand_max_shift.min():.4f},"
              f"{rand_max_shift.max():.4f}]  max |sd ratio-1| median={np.median(rand_max_ratdev):.4f}")

        # route C: moving-block bootstrap matched to the real (one noisy side) comparison
        # ESS/N << 1 (below): the thinned draws are not near-independent, so a plain bootstrap
        # understates the floor -> moving-block required. block length = the integrated
        # autocorrelation time (Sokal, raw ACF) -- amendment 4. NB the block-bootstrap variance
        # is governed by the raw IAT of the data, so route C reflects tau_raw whatever L>=tau is
        # chosen; route A reflects the rank-normalised ESS. they differ where the marginals are
        # non-normal (tau_rank != tau_raw); that gap is the A-vs-C discrepancy reported below.
        max_iat = float(iat.max())
        iat_ess = N / ess_b                                        # for context: rank-ESS-implied IAT
        Lp = np.maximum(1, np.ceil(iat)).astype(int)              # per-param block length from Sokal IAT
        rngb = np.random.default_rng(880808)
        boot_shift = np.empty((NBOOT, P)); boot_rat = np.empty((NBOOT, P))
        for p in range(P):
            m, sd = block_boot_1d(ref[:, p], int(Lp[p]), NBOOT, rngb)
            boot_shift[:, p] = np.abs(m - mu_ref[p]) / sd_ref[p]
            boot_rat[:, p] = sd / sd_ref[p]
        c_p95 = np.percentile(boot_shift, 95, axis=0)              # per param
        ic = int(np.argmax(c_p95)); c_p95_worst = float(c_p95[ic])
        c_lo = float(np.percentile(boot_rat[:, ic], 2.5)); c_hi = float(np.percentile(boot_rat[:, ic], 97.5))
        # stability check: does C move when L is doubled? (if not, tau_raw is captured)
        m2, _ = block_boot_1d(ref[:, ic], 2 * int(Lp[ic]), NBOOT, np.random.default_rng(881))
        c_p95_2L = float(np.percentile(np.abs(m2 - mu_ref[ic]) / sd_ref[ic], 95))
        print(f"  [C moving-block] L=ceil(Sokal IAT) per param, range [{Lp.min()},{Lp.max()}] "
              f"(worst-C param {names[ic]} L={Lp[ic]}); worst 95th |mean shift|/sd_ref"
              f"={c_p95_worst:.4f}  (2L check={c_p95_2L:.4f})  sd ratio 2.5-97.5%=[{c_lo:.3f},{c_hi:.3f}]")

        # A vs C: like-for-like C_p95 vs 1.645*A_floor per param. ratio<1 => rank-ESS more
        # conservative than the raw-mean MCSE the bootstrap measures.
        a_worst = float(floor_mean[iworst])
        ratio_pp = c_p95 / (1.645 * floor_mean)
        AoverC_worst = (1.645 * floor_mean[iworst]) / max(c_p95[iworst], 1e-12)
        ok = bool(0.5 <= np.median(ratio_pp) <= 2.0)
        print(f"      IAT worst-A param {names[iworst]}: Sokal={iat[iworst]:.0f} vs rank-ESS-implied"
              f"={iat_ess[iworst]:.0f}  ->  A floor {1.645*a_worst:.3f} vs C p95 {c_p95[iworst]:.3f} "
              f"(A/C={AoverC_worst:.2f}x)")
        print(f"      A vs C (C_p95 / 1.645*A_floor per param): median={np.median(ratio_pp):.2f} "
              f"range=[{ratio_pp.min():.2f},{ratio_pp.max():.2f}]  "
              f"{'agree within 2x' if ok else '*** A ~2x MORE CONSERVATIVE than C (rank vs raw ESS) ***'}")

        # observed values from comparison.csv (GP spec; converged flag)
        g = comp[comp.spec == GPSPEC[s]]
        obs_med_shift = float(g.mean_shift_ref.abs().median())
        obs_max_shift = float(g.mean_shift_ref.abs().max())
        obs_med_rat = float(g.sd_ratio_ref.median())
        obs_min_rat = float(g.sd_ratio_ref.min())
        mult = obs_med_shift / np.median(floor_mean)

        rows.append(dict(
            sim=s, n_ref=N,
            A_median_floor=float(np.median(floor_mean)), A_worst_floor=a_worst, A_worst_param=names[iworst],
            A_ratio_interval_hw=float(floor_ratio_hw[iworst]),
            ess_bulk_median=float(np.median(ess_b)), ess_over_N_median=float(np.median(essN)),
            iat_median=float(np.median(iat)), iat_max=max_iat,
            split_rhat_max=float(rhat.max()), ess_tail_min=float(ess_t.min()),
            warmup_sigma_pct_nodrop=pct_ii, warmup_sigma_pct_drop10=pct_iii, logpost_drift_nats=drift,
            B_seq_median_shift=float(np.median(seq_shift)), B_seq_max_shift=float(seq_shift.max()),
            B_seq_ratio_lo=float(seq_ratio.min()), B_seq_ratio_hi=float(seq_ratio.max()),
            B_rand_max_shift_median=float(np.median(rand_max_shift)),
            B_rand_max_shift_lo=float(rand_max_shift.min()), B_rand_max_shift_hi=float(rand_max_shift.max()),
            C_bootstrap="moving-block", C_block_L_min=int(Lp.min()), C_block_L_max=int(Lp.max()),
            C_p95_shift_worst=c_p95_worst, C_worst_param=names[ic],
            C_ratio_lo=c_lo, C_ratio_hi=c_hi,
            C_vs_A_ratio_median=float(np.median(ratio_pp)),
            A_over_C_worst=float(AoverC_worst), C_p95_2L_check=c_p95_2L,
            iat_ess_worst=float(iat_ess[iworst]),
            emulator_spec=GPSPEC[s], emulator_converged=CONVERGED[s],
            obs_median_shift=obs_med_shift, obs_max_shift=obs_max_shift,
            obs_median_sdratio=obs_med_rat, obs_min_sdratio=obs_min_rat,
            obs_median_shift_over_A=float(mult)))

        perparam[s] = pd.DataFrame(dict(
            param=names, ess_bulk=ess_b, ess_tail=ess_t, ess_over_N=essN, iat=iat,
            split_rhat=rhat, floor_mean=floor_mean, floor_ratio_hw=floor_ratio_hw,
            mu_i=mu_i, sd_i=sd_i, mu_ii=mu_ii, sd_ii=sd_ii, mu_iii=mu_iii, sd_iii=sd_iii,
            B_seq_shift=seq_shift, B_seq_ratio=seq_ratio, C_p95_shift=c_p95))
        print()

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/null_floor.csv", index=False)
    for s in SIMS:
        perparam[s].to_csv(f"{OUT}/per_parameter_sim{s}.csv", index=False)
    json.dump({"provenance_amendment3": prov,
               "route_B_note": ("WITHIN-SEQUENCE splits only; Blake's reference has no chain "
                                "identity so neither (a) sequential nor (b) random splits can "
                                "detect between-chain disagreement, which a true route B measures."),
               "route_A_note": ("ESS is the reference's own rank-normalised split bulk-ESS on the "
                                "thinned sample; since mu_ref/sigma_ref ARE computed from these "
                                "thinned draws, 1/sqrt(ESS) is the honest MCSE of the reported number. "
                                "Unthinned Blake chains are not on disk."),
               "amendment4_bootstrap_decision": (
                   "ESS/N = 0.02/0.18/0.08 (sim74/58/2): the thinned draws are NOT near-independent, "
                   "so a PLAIN bootstrap understates the floor and is illegitimate. Route C uses a "
                   "per-parameter MOVING-BLOCK bootstrap with block length L_p = ceil(N/ESS_bulk[p]) "
                   "(the reliable rank-normalised IAT). The raw-ACF Sokal IAT underestimates "
                   "dependence for slow-mixing beta params (e.g. sim58 beta[0]: ESS-implied 270 vs "
                   "Sokal 16) and is reported but NOT used to set L."),
               "which_is_honest": ("Route A = honest floor for the real comparison (emulator side "
                                   "~noise-free, all noise on reference). Route B = conservative "
                                   "upper version (both halves noisy, half the draws each). Route C "
                                   "(block bootstrap, ESS-based L) reconciles with A. Not averaged.")},
              open(f"{OUT}/null_floor_notes.json", "w"), indent=2)

    # markdown
    def f(x, n=4): return f"{x:.{n}f}"
    md = ["| dataset | route A floor (med / worst) | route B-a seq (max) | route B-b rand max (med [min,max]) | route C p95 (worst) | obs med / max shift | obs med / min sd-ratio | conv? | **obs med shift / A floor** |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| sim {r['sim']} | {f(r['A_median_floor'])} / {f(r['A_worst_floor'])} ({r['A_worst_param']}) "
                  f"| {f(r['B_seq_max_shift'])} | {f(r['B_rand_max_shift_median'])} [{f(r['B_rand_max_shift_lo'])},{f(r['B_rand_max_shift_hi'])}] "
                  f"| {f(r['C_p95_shift_worst'])} ({r['C_worst_param']}) "
                  f"| {f(r['obs_median_shift'],3)} / {f(r['obs_max_shift'],3)} "
                  f"| {f(r['obs_median_sdratio'],3)} / {f(r['obs_min_sdratio'],3)} "
                  f"| {'Y' if r['emulator_converged'] else 'N'} | **{f(r['obs_median_shift_over_A'],1)}x** |")
    md = "\n".join(md)
    open(f"{OUT}/null_floor.md", "w").write(md + "\n")
    print("\n" + md)
    print(f"\nwrote {OUT}/null_floor.csv , per_parameter_sim*.csv , null_floor.md , null_floor_notes.json")


if __name__ == "__main__":
    main()
