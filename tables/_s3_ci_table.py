"""per-parameter 95% credible-interval table, sim 58: Blake reference vs the converged GP emulator.
only gp_ratquad_sim58_rep5 (the one converged run) gets a pooled interval. intervals are
equal-tailed (2.5/50/97.5), not HPD; the primary scale is the sampling (inference) scale both
posteriors are stored on, with natural-scale values added alongside.

beta block: sampling beta[0] is the log RW step-SD hyperparameter and beta[1..20] the 20
non-centred increments; the natural transmission-rate path is exp(cumsum(increments*sd)), so the
natural transmission-rate columns are cumulative and not independent across steps. endpoint MCSE
(sampling scale) uses a moving-block bootstrap reusing the null-floor per-parameter IATs. writes
results/stage3_emulator_mcmc/ci_table_sim58.csv (new file only).
"""
import sys, math
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd
from scipy.special import expit
from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS
from _s2_josh_reference import load_josh_reference

SIM = 58
FULL = "results/stage3_emulator_mcmc/full/gp_ratquad_sim58_rep5"
SCRATCH = "results/stage3_emulator_mcmc/ref_cache"
COMP = "results/stage3_emulator_mcmc/comparison.csv"
NFPP = "results/reference_null_floor/per_parameter_sim58.csv"
OUT = "results/stage3_emulator_mcmc/ci_table_sim58.csv"
BURN = 500_000; QS = (2.5, 50.0, 97.5); NBOOT_REF = 1000; NBOOT_GP = 200

lp = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS)
NAMES = lp.get_param_names()
BIDX = [i for i, n in enumerate(NAMES) if n.startswith("beta")]     # 9..29 (21)
IPI = [i for i, n in enumerate(NAMES) if n.startswith("pi")]
II0 = NAMES.index("i0"); IMM = NAMES.index("matrix_modifiers"); IPS = NAMES.index("psir")
ITH = NAMES.index("theta"); B0 = BIDX[0]


def iat_sokal(x, c=5.0):
    x = np.asarray(x, float) - x.mean(); n = len(x)
    f = np.fft.fft(x, n=2 * n); acf = np.fft.ifft(f * np.conj(f))[:n].real
    if acf[0] == 0: return 1.0
    acf /= acf[0]; cs = np.cumsum(acf[1:]); tau = 1.0
    for M in range(1, n):
        tau = 1.0 + 2.0 * cs[M - 1]
        if M >= c * tau: break
    return float(max(tau, 1.0))


def to_natural(S):
    """sampling (n,31) -> natural (n,31). elementwise for all but the beta path."""
    nat = S.copy()
    nat[:, IPI] = expit(S[:, IPI]); nat[:, II0] = expit(S[:, II0])
    nat[:, ITH] = np.exp(S[:, ITH]); nat[:, IMM] = np.exp(S[:, IMM]); nat[:, B0] = np.exp(S[:, B0])
    block = S[:, BIDX]                                              # (n,21)
    sd = np.exp(block[:, 0]); incr = block[:, 1:] * sd[:, None]
    path = np.exp(np.cumsum(incr, axis=1))                          # (n,20) transmission-rate path
    nat[:, BIDX[1]:BIDX[-1] + 1] = path
    return nat


def mbb_endpoint_mcse(x, L, nboot, seed):
    rng = np.random.default_rng(seed); n = len(x); nblk = math.ceil(n / L); ar = np.arange(L)
    est = np.empty((nboot, 2))
    for b in range(nboot):
        idx = ((rng.integers(0, n, nblk)[:, None] + ar[None, :]) % n).ravel()[:n]
        est[b] = np.percentile(x[idx], [2.5, 97.5])
    return est.std(0)                                              # (mcse_lo, mcse_hi)


def mbb_endpoint_mcse_joint(X, L, nboot, seed):
    """GP: one block index for all params (joint), returns (P,2) endpoint MCSE."""
    rng = np.random.default_rng(seed); n = len(X); nblk = math.ceil(n / L); ar = np.arange(L)
    lo = np.empty((nboot, X.shape[1])); hi = np.empty((nboot, X.shape[1]))
    for b in range(nboot):
        idx = ((rng.integers(0, n, nblk)[:, None] + ar[None, :]) % n).ravel()[:n]
        q = np.percentile(X[idx], [2.5, 97.5], axis=0); lo[b] = q[0]; hi[b] = q[1]
    return np.stack([lo.std(0), hi.std(0)], axis=1)


def main():
    ref = np.asarray(load_josh_reference(SIM, SCRATCH, verbose=False)["X"], np.float64)
    gp = np.stack([np.load(f"{FULL}/chain{c}_full.npy")[BURN:] for c in range(4)], 0).reshape(-1, 31).astype(np.float64)
    print(f"ref {ref.shape}  gp pooled {gp.shape}")
    # validate vectorised natural transform against the codebase function (beta path)
    chk = [np.abs(to_natural(ref[j:j + 1])[0, BIDX[1]:BIDX[-1] + 1] - PRIORS["beta"].sample_to_value(ref[j, BIDX])).max()
           for j in range(50)]
    assert max(chk) < 1e-10, f"vectorised beta path != sample_to_value ({max(chk)})"
    print(f"beta path vectorisation validated vs sample_to_value (max abs diff {max(chk):.1e})")

    # significant figures from reference bulk ESS
    pp = pd.read_csv(NFPP).set_index("param")
    ess_med = float(pp["ess_bulk"].median())
    NSF = int(math.ceil(math.log10(math.sqrt(ess_med)))) + 1
    print(f"reference bulk ESS median={ess_med:.0f} -> rel MCSE~{1/math.sqrt(ess_med):.3f} -> NSF={NSF}")

    comp = pd.read_csv(COMP); comp = comp[comp.spec == "gp_ratquad_sim58_rep5"].set_index("param")
    ref_q = np.percentile(ref, QS, axis=0)          # (3,31) lo,med,hi
    gp_q = np.percentile(gp, QS, axis=0)
    natR = to_natural(ref); natG = to_natural(gp)
    natR_q = np.percentile(natR, QS, axis=0); natG_q = np.percentile(natG, QS, axis=0)

    # truth (sampling), natural
    truth = json.load(open("data/sim_params.json"))[SIM]
    ts = lp.param_value_dict_to_array(truth).astype(float)         # sampling scale
    tn = to_natural(ts[None, :])[0]

    # GP IAT + endpoint MCSE (joint, expected negligible)
    gp_iat = np.array([iat_sokal(gp[:, p]) for p in range(31)])
    Lgp = int(math.ceil(gp_iat.max()))
    gp_mcse = mbb_endpoint_mcse_joint(gp, Lgp, NBOOT_GP, 7)        # (31,2)
    print(f"GP joint block L={Lgp} (max IAT {gp_iat.max():.0f}); GP endpoint MCSE max={gp_mcse.max():.2e}")

    rows = []; nat_label = {}
    for p, nm in enumerate(NAMES):
        L = int(math.ceil(float(pp.loc[nm, "iat"])))
        r_mcse = mbb_endpoint_mcse(ref[:, p], L, NBOOT_REF, 1000 + p)
        rlo, rmed, rhi = ref_q[0, p], ref_q[1, p], ref_q[2, p]
        glo, gmed, ghi = gp_q[0, p], gp_q[1, p], gp_q[2, p]
        wr = (ghi - glo) / (rhi - rlo)
        sdr = float(comp.loc[nm, "sd_ratio_ref"])
        skew = (wr / sdr > 2) or (wr / sdr < 0.5)
        intersect = not (ghi < rlo or rhi < glo)
        rmed_in_gp = glo <= rmed <= ghi
        gmed_in_ref = rlo <= gmed <= rhi
        # fragile non-intersection: gap < 2 * reference endpoint MCSE at the bounding endpoint
        fragile = ""
        if not intersect:
            if ghi < rlo:
                gap = rlo - ghi; em = r_mcse[0]                    # reference 2.5 endpoint
            else:
                gap = glo - rhi; em = r_mcse[1]                    # reference 97.5 endpoint
            fragile = "Y" if gap < 2 * em else "N"
        # natural label
        if nm == "beta[0]":
            lab = "RW step SD"
        elif nm.startswith("beta["):
            k = int(nm[5:-1]); lab = f"transmission rate step {k}"
        else:
            lab = {"theta": "overdispersion", "matrix_modifiers": "child-susceptibility modifier",
                   "i0": "initial infectious prop.", "psir": "psir (natural)"}.get(nm,
                   "immunity prop." if nm.startswith("pi") else nm)
        nat_label[nm] = lab
        rows.append(dict(
            param=nm, ref_lo=rlo, ref_median=rmed, ref_hi=rhi,
            ref_lo_mcse=r_mcse[0], ref_hi_mcse=r_mcse[1],
            gp_lo=glo, gp_median=gmed, gp_hi=ghi, gp_lo_mcse=gp_mcse[p, 0], gp_hi_mcse=gp_mcse[p, 1],
            width_ratio=wr, sd_ratio_comparison=sdr, skew_flag=skew,
            intervals_intersect=intersect, ref_median_in_gp=rmed_in_gp, gp_median_in_ref=gmed_in_ref,
            nonintersect_fragile=fragile,
            natural_meaning=lab,
            nat_ref_lo=natR_q[0, p], nat_ref_median=natR_q[1, p], nat_ref_hi=natR_q[2, p],
            nat_gp_lo=natG_q[0, p], nat_gp_median=natG_q[1, p], nat_gp_hi=natG_q[2, p],
            true_sampling=ts[p], true_natural=tn[p],
            true_in_ref=bool(rlo <= ts[p] <= rhi), true_in_gp=bool(glo <= ts[p] <= ghi)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    # reporting
    med_wr = float(df.width_ratio.median()); med_sdr = float(df.sd_ratio_comparison.median())
    agree = abs(med_wr - med_sdr) / med_sdr < 0.1
    nn = int(df.intervals_intersect.sum())
    combo = df.groupby(["ref_median_in_gp", "gp_median_in_ref"]).size().to_dict()
    skewed = df[df.skew_flag].param.tolist()
    fragile_p = df[(df.nonintersect_fragile == "Y")].param.tolist()

    def s(x): return f"{x:.{NSF}g}"
    print(f"\n=== KEY RESULTS ===")
    print(f"median width ratio (intervals)={med_wr:.4f}  median sd_ratio (comparison.csv)={med_sdr:.4f}  "
          f"agree(<10%)={agree}")
    print(f"intervals intersect: {nn}/31")
    print(f"4-way (ref_med_in_gp, gp_med_in_ref) counts: "
          + ", ".join(f"({a},{b}):{c}" for (a, b), c in sorted(combo.items())))
    print(f"skew-flagged (width_ratio vs sd_ratio >2x): {skewed if skewed else 'none'}")
    print(f"non-intersection fragile (gap<2*ref endpoint MCSE): {fragile_p if fragile_p else 'none'}")
    print(f"significant figures used: {NSF} (from reference bulk ESS median {ess_med:.0f})")

    # markdown: sampling-scale table + comparison + truth indicators
    md = [f"**sim 58 — 95% equal-tailed credible intervals (sampling scale), {NSF} sig figs. "
          f"Reference = Blake full-simulator posterior (9,999 draws); GP = converged rational-quadratic "
          f"emulator (2,000,000 pooled draws). MCSE = moving-block bootstrap endpoint SE.**", "",
          "| param | ref 2.5 / med / 97.5 | ref endpt MCSE (lo,hi) | GP 2.5 / med / 97.5 | GP MCSE | width ratio | intersect | ref med∈GP | GP med∈ref | truth∈ref/GP |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['param']} | {s(r['ref_lo'])} / {s(r['ref_median'])} / {s(r['ref_hi'])} "
                  f"| {s(r['ref_lo_mcse'])}, {s(r['ref_hi_mcse'])} "
                  f"| {s(r['gp_lo'])} / {s(r['gp_median'])} / {s(r['gp_hi'])} | {s(r['gp_lo_mcse'])} "
                  f"| {s(r['width_ratio'])} | {'Y' if r['intervals_intersect'] else 'N'}"
                  f"{'*' if r['nonintersect_fragile']=='Y' else ''} "
                  f"| {'Y' if r['ref_median_in_gp'] else 'N'} | {'Y' if r['gp_median_in_ref'] else 'N'} "
                  f"| {'Y' if r['true_in_ref'] else 'N'}/{'Y' if r['true_in_gp'] else 'N'} |")
    md += ["", "*\\* non-intersection within 2× the reference endpoint MCSE — do not lean on the verdict.*",
           "", f"**Natural scale (interpretable); beta[0]→RW step SD, beta[k≥1]→transmission rate step k "
           f"(cumulative RW reconstruction, NOT independent across steps).**", "",
           "| param | meaning | ref 2.5 / med / 97.5 (natural) | GP 2.5 / med / 97.5 (natural) | truth (natural) |",
           "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['param']} | {r['natural_meaning']} "
                  f"| {s(r['nat_ref_lo'])} / {s(r['nat_ref_median'])} / {s(r['nat_ref_hi'])} "
                  f"| {s(r['nat_gp_lo'])} / {s(r['nat_gp_median'])} / {s(r['nat_gp_hi'])} | {s(r['true_natural'])} |")
    md_str = "\n".join(md)
    open("results/reference_null_floor/ci_table_sim58.md", "w").write(md_str + "\n")   # md sibling, not in stage3
    print("\n" + md_str)
    print(f"\nNOTE (truth column): distance from the true value does not validate an emulator "
          f"(Bevins et al.): a reference posterior can be far from truth while an emulator reproduces "
          f"it exactly. The truth columns are context, not the test.")
    print(f"\nwrote {OUT} and ci_table_sim58.md")


if __name__ == "__main__":
    main()
