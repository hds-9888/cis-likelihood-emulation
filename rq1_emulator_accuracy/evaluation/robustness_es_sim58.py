"""single-cell robustness check: does the ghost-mode finding survive better training of the
diversified NN ensemble?

cell = sim 58, diversified, n=10000, chosen because its epoch-convergence diagnostic showed
the largest 300->best val-NRMSE gain (~28% at 600, ~48% at 1200) — the strongest version of
the "it was under-trained" objection. the production checkpoint (300 epochs) and the
early-stopped one (ES cap 1500) are scored on the same existing sets A and B; neither set is
rebuilt.

>20% relative movement counts as material (the kernel-sweep convention): ghosts persist if
set-A NRMSE improves but the argmax gap and sigma-ratio do not; ghosts shrink if the latter
improve materially; otherwise ambiguous. read-only on all inputs.
"""
from __future__ import annotations

import os
import sys
import warnings

sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed")
sys.path.insert(0, "CIS-seir")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import *
import _nn_ensemble_common as C
# reuse the existing NN-sweep argmax recipe + bounds + simulator wrappers so
# the definition cannot drift from the kernel-LC family's
# (_kernel_lc_sim74.py:292-336) argmax_pre_screen.
import nn_learning_curve as NN


SIM = 58
N_TRAIN = 10_000
OUT_DIR = "results/figures"
PROD_CKPT = "models/ensemble_div_sim58_n10000.pt"
SCRA_CKPT = "models_es/ensemble_div_sim58_n10000.pt"
SETA_PATH = "data/setA_sim58.csv"
SETB_PATH = "data/setB_sim58.csv"


def load_ensemble(path: str, device: torch.device):
    ck = torch.load(path, map_location=device, weights_only=False)
    members = C.reconstruct_members(ck, device=device)
    stats = C.standardisation_from_checkpoint(ck)
    return ck, members, stats


def parallel_logprior(lp, X):
    return np.asarray(Parallel(n_jobs=-1)(
        delayed(NN.call_logprior)(lp, t) for t in X))


def score_one_checkpoint(label, path, lp, X_A, y_A_logpost, X_B, y_B_logpost,
                         lo, hi, device):
    print(f"\n--- {label}: {path} ---")
    ck, members, stats = load_ensemble(path, device)
    print(f"  reconstructed {len(members)} members  | "
          f"ensemble_kind={ck.get('ensemble_kind')}")

    # log-prior at A and B (deterministic across checkpoints; cached cheaply)
    logprior_A = parallel_logprior(lp, X_A)
    logprior_B = parallel_logprior(lp, X_B)

    # ensemble mean + std predicted log-likelihood on set A and set B
    mean_A, std_A = NN.ensemble_predict_raw(members, X_A.astype(np.float32), stats, device)
    mean_B, std_B = NN.ensemble_predict_raw(members, X_B.astype(np.float32), stats, device)
    pred_logpost_A = mean_A + logprior_A
    pred_logpost_B = mean_B + logprior_B

    # local NRMSE (within-set range, raw log-lik / log-post units; both axes are
    # in nats so this normaliser is dimensionless)
    def local_nrmse(y_true, y_pred):
        rng = float(y_true.max() - y_true.min())
        if rng <= 0:
            return float("nan")
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)) / rng)
    nrmse_A = local_nrmse(y_A_logpost, pred_logpost_A)
    nrmse_B = local_nrmse(y_B_logpost, pred_logpost_B)

    # σ-ratio (median ensemble member-spread std)
    sigma_A = float(np.median(std_A))
    sigma_B = float(np.median(std_B))
    sigma_ratio = sigma_B / sigma_A if sigma_A > 0 else float("inf")

    # argmax phantom-peak gap — imported, not re-implemented
    print(f"  running argmax screen (Sobol 5000 + L-BFGS-B top-10)...")
    am = NN.argmax_screen(members, lp, lo, hi, stats, device)
    print(f"    argmax: pred_logpost={am['pred_logpost']:+.0f}  "
          f"true_logpost={am['true_logpost']:+.1f}  gap={am['gap']:+.0f}  "
          f"D={am['D_argmax']:+.2f}")

    return dict(
        label=label, ckpt_path=path,
        nrmse_A=nrmse_A, nrmse_B=nrmse_B,
        sigma_A=sigma_A, sigma_B=sigma_B, sigma_ratio=sigma_ratio,
        pred_logpost_A=pred_logpost_A, pred_logpost_B=pred_logpost_B,
        std_A=std_A, std_B=std_B,
        argmax_pred=float(am["pred_logpost"]),
        argmax_true=float(am["true_logpost"]),
        argmax_gap=float(am["gap"]),
        argmax_sigma=float(am["sigma_at_argmax"]),
        argmax_D=float(am["D_argmax"]),
        n_lbfgs_fail=int(am["n_refine_failed"]),
    )


def relmove_pct(prod_val, es_val):
    if abs(prod_val) > 1e-9:
        return (es_val - prod_val) / abs(prod_val) * 100.0
    return float("nan")


def classify(prod, es, material_pct=20.0):
    """the user-specified rubric."""
    setA_nrmse_imp = relmove_pct(prod["nrmse_A"], es["nrmse_A"])  # negative = improved
    argmax_move = relmove_pct(abs(prod["argmax_gap"]), abs(es["argmax_gap"]))
    sigma_move = relmove_pct(prod["sigma_ratio"], es["sigma_ratio"])

    setA_improved = setA_nrmse_imp < -material_pct
    argmax_material = abs(argmax_move) > material_pct
    sigma_material = abs(sigma_move)  > material_pct
    argmax_improved = argmax_move < -material_pct
    sigma_improved = sigma_move  < -material_pct

    if setA_improved and not argmax_material and not sigma_material:
        verdict = "GHOSTS PERSIST"
        reason = (f"Set A NRMSE improved {setA_nrmse_imp:.1f}% (>20%); argmax gap "
                  f"moved {argmax_move:+.1f}% and σ-ratio moved {sigma_move:+.1f}% "
                  f"(neither exceeds ±20%).")
    elif (argmax_improved or sigma_improved):
        verdict = "GHOSTS SHRINK"
        reason = (f"argmax gap moved {argmax_move:+.1f}% and/or σ-ratio moved "
                  f"{sigma_move:+.1f}% — at least one improved by >20%.")
    else:
        verdict = "AMBIGUOUS"
        reason = (f"Set A NRMSE move {setA_nrmse_imp:+.1f}%, argmax {argmax_move:+.1f}%, "
                  f"σ-ratio {sigma_move:+.1f}% — no clean improvement signal.")
    return verdict, reason


def plot_2x2(prod, es, y_A_logpost, y_B_logpost, out_pdf):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.4), sharex=False, sharey=False)
    panels = [
        (axes[0, 0], y_A_logpost, prod["pred_logpost_A"], "Set A   (production, 300 ep)",  "#1f77b4"),
        (axes[0, 1], y_B_logpost, prod["pred_logpost_B"], "Set B   (production, 300 ep)",  "#d62728"),
        (axes[1, 0], y_A_logpost, es["pred_logpost_A"],   "Set A   (early-stopped)",        "#1f77b4"),
        (axes[1, 1], y_B_logpost, es["pred_logpost_B"],   "Set B   (early-stopped)",        "#d62728"),
    ]
    for ax, y_true, y_pred, title, c in panels:
        ax.scatter(y_true, y_pred, s=8, alpha=0.4, color=c, edgecolor="none")
        lo = min(float(y_true.min()), float(y_pred.min()))
        hi = max(float(y_true.max()), float(y_pred.max()))
        ax.plot([lo, hi], [lo, hi], lw=0.9, color="black", linestyle="--", alpha=0.7)
        ax.set_xlabel("true log-posterior (simulator)")
        ax.set_ylabel("predicted log-posterior (ensemble mean + analytic prior)")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Robustness check, sim {SIM}: pred vs true log-posterior — "
                 f"300-epoch (top) vs early-stopped (bottom)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    print(f"=== robustness_es_sim58  cell: sim {SIM} ===")
    for p in (PROD_CKPT, SCRA_CKPT, SETA_PATH, SETB_PATH):
        if not os.path.exists(p):
            sys.exit(f"missing: {p}")

    device = torch.device("cpu")

    # simulator + bounds + set A/B — same recipe as nn_learning_curve
    lp = NN.setup_sim(SIM)
    lo, hi = NN.lhs_bounds(SIM)
    PARAM_NAMES = lp.get_param_names()

    dfA = pd.read_csv(SETA_PATH); dfB = pd.read_csv(SETB_PATH)
    X_A = dfA[PARAM_NAMES].values.astype(np.float64)
    X_B = dfB[PARAM_NAMES].values.astype(np.float64)
    y_A_logpost = dfA["true_logpost"].values.astype(np.float64)
    y_B_logpost = dfB["true_logpost"].values.astype(np.float64)
    print(f"  Set A: N={len(X_A)}  source={dfA.source.iloc[0]}")
    print(f"  Set B: N={len(X_B)}  source={dfB.source.iloc[0]}")
    print(f"  prior box: lo/hi shapes {lo.shape}/{hi.shape}")

    prod = score_one_checkpoint("production-300ep", PROD_CKPT, lp,
                                 X_A, y_A_logpost, X_B, y_B_logpost, lo, hi, device)
    es = score_one_checkpoint("early-stopped",    SCRA_CKPT, lp,
                                 X_A, y_A_logpost, X_B, y_B_logpost, lo, hi, device)

    # ─ side-by-side table ──────────────────────────────────────────────────
    rows = [
        ("Set A local NRMSE",       prod["nrmse_A"],     es["nrmse_A"]),
        ("Set B local NRMSE",       prod["nrmse_B"],     es["nrmse_B"]),
        ("argmax gap (nats)",       prod["argmax_gap"],  es["argmax_gap"]),
        ("argmax true_logpost",     prod["argmax_true"], es["argmax_true"]),
        ("argmax pred_logpost",     prod["argmax_pred"], es["argmax_pred"]),
        ("argmax sigma_at_argmax",  prod["argmax_sigma"],es["argmax_sigma"]),
        ("argmax D",                prod["argmax_D"],    es["argmax_D"]),
        ("sigma_A (median std)",    prod["sigma_A"],     es["sigma_A"]),
        ("sigma_B (median std)",    prod["sigma_B"],     es["sigma_B"]),
        ("sigma-ratio (B/A)",       prod["sigma_ratio"], es["sigma_ratio"]),
        ("Set A pred_logpost median", float(np.median(prod["pred_logpost_A"])),
                                      float(np.median(es["pred_logpost_A"]))),
        ("Set B pred_logpost median", float(np.median(prod["pred_logpost_B"])),
                                      float(np.median(es["pred_logpost_B"]))),
    ]
    print("\n" + "=" * 80)
    print(f"{'metric':<32}  {'300-epoch':>14}  {'early-stopped':>14}  {'Δ rel %':>10}")
    print("-" * 80)
    for name, p, e in rows:
        d = relmove_pct(p, e)
        print(f"  {name:<30}  {p:>14.4f}  {e:>14.4f}  {d:>+9.2f}%")

    # ─ verdict ─────────────────────────────────────────────────────────────
    verdict, reason = classify(prod, es)
    print(f"\nVERDICT: {verdict}")
    print(f"  reason: {reason}")
    print(f"  rubric: >20% relative movement = 'material'")

    # ─ save artefacts ──────────────────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = f"{OUT_DIR}/robustness_es_sim58.csv"
    pdf_path = f"{OUT_DIR}/robustness_es_sim58.pdf"
    df_out = pd.DataFrame(
        [(name, p, e, relmove_pct(p, e)) for name, p, e in rows],
        columns=["metric", "production_300ep", "early_stopped", "delta_rel_pct"])
    df_out.to_csv(csv_path, index=False)
    print(f"\nSaved CSV : {csv_path}")
    plot_2x2(prod, es, y_A_logpost, y_B_logpost, pdf_path)
    print(f"Saved PDF : {pdf_path}")

    # ─ plain-English read ────────────────────────────────────────────────────
    print(f"\n--- plain-English read ---")
    setA_imp = -relmove_pct(prod["nrmse_A"], es["nrmse_A"])
    setB_imp = -relmove_pct(prod["nrmse_B"], es["nrmse_B"])
    argmax_move = relmove_pct(abs(prod["argmax_gap"]), abs(es["argmax_gap"]))
    sigma_move = relmove_pct(prod["sigma_ratio"], es["sigma_ratio"])
    print(
        f"  Set A local NRMSE improved by {setA_imp:.1f}% under early stopping "
        f"(prod {prod['nrmse_A']:.4f} → ES {es['nrmse_A']:.4f}); "
        f"Set B by {setB_imp:.1f}%. "
        f"argmax gap moved {argmax_move:+.1f}% in magnitude "
        f"(prod {prod['argmax_gap']:+.0f} → ES {es['argmax_gap']:+.0f}); "
        f"σ-ratio (Set B / Set A median std) moved {sigma_move:+.1f}% "
        f"(prod {prod['sigma_ratio']:.3f} → ES {es['sigma_ratio']:.3f}). "
        f"Classification → {verdict}: {reason}"
    )


if __name__ == "__main__":
    main()
