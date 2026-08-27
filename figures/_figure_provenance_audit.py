"""figure-provenance audit. the dissertation chapter .tex files are not in this
repo (0 \\includegraphics across all repo .tex), so this audits the styled
figures/ set (the conventional \\includegraphics target) against each figure's
apparent upstream / same-plot files elsewhere in the repo. report only; regenerates
nothing. writes results/figure_provenance_audit.csv.

'apparent source' = the most-recent file that appears to be the same figure at an
earlier pipeline stage (raw diagnostic behind a styled copy) or a parallel
regeneration (e.g. the ES version under results/nn_es3000/figures). source_kind
labels which, so the reader can judge whether an older figures/ copy is truly stale.
"""
import os, csv

# figures/<name>.pdf -> list of (candidate_path, kind)
CAND = {
    "fig_learning_curves": [
        ("results/figures/01_prior_space_accuracy/fig1_prior_nrmse_vs_n.pdf", "section_copy"),
        ("results/nn_es3000/figures/fig1_prior_nrmse_vs_n_es.pdf", "es_variant")],
    "fig_posterior_region_error": [
        ("results/figures/02_posterior_region_accuracy/fig2_posterior_error_by_class.pdf", "section_copy"),
        ("results/nn_es3000/figures/fig2_posterior_error_by_class_es.pdf", "es_variant")],
    "fig_kl_divergence": [
        ("results/figures/03_kl_divergence/fig4_kl_bits.pdf", "section_copy"),
        ("results/nn_es3000/figures/fig4_kl_nats_es.pdf", "es_variant")],
    "fig_computational_cost": [
        ("results/figures/06_computational_cost/speed/fig_rq2_cost_breakdown.pdf", "section_copy"),
        ("results/nn_es3000/figures/fig_computational_cost.pdf", "es_variant")],
    "fig_marginal_posteriors_sim58": [
        ("results/figures/05_emulator_mcmc/posterior_comparison/fig_diag_marginal_gp_ratquad_sim58_rep5.pdf", "raw_diagnostic")],
    "fig_marginal_posteriors_nn_sim2": [
        ("results/figures/05_emulator_mcmc/posterior_comparison/fig_diag_marginal_nn_nn_tuned_sim2_rep4.pdf", "raw_diagnostic")],
    "fig_gp_regression_1d": [
        ("results/figures/00_methods/gp_intro_prior_posterior.pdf", "raw_diagnostic")],
    "fig_mlp_schematic": [
        ("results/figures/mlp_schematic.pdf", "raw_diagnostic"),
        ("results/figures/00_methods/mlp_schematic.pdf", "section_copy")],
    "fig_nn_ensemble": [
        ("results/figures/00_methods/nn_ensemble_intro_sin.pdf", "raw_diagnostic")],
    "fig_synthetic_trajectories": [
        ("results/figures/00_methods/synthetic_data_trajectories_sharedy.pdf", "raw_diagnostic"),
        ("results/figures/00_methods/synthetic_data_trajectories_freey.pdf", "raw_diagnostic")],
    "fig_lhs_strata_dimension": [
        ("figures/lhs_dimensionality.pdf", "raw_diagnostic")],
    "fig_gp_ard_samples": [],          # no upstream located
    "lhs_dimensionality": [],          # raw itself (kept in figures/), no upstream
}


def mt(p):
    return os.path.getmtime(p) if os.path.exists(p) else None


def iso(t):
    import datetime
    return datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S") if t else ""


def main():
    rows = []
    for f in sorted(os.listdir("figures")):
        if not f.endswith(".pdf"):
            continue
        ref = f"figures/{f}"
        stem = f[:-4]
        rmt = mt(ref)
        cands = [(p, k, mt(p)) for p, k in CAND.get(stem, []) if mt(p) is not None]
        if cands:
            src_path, src_kind, src_mt = max(cands, key=lambda x: x[2])
        else:
            src_path, src_kind, src_mt = "", "none_found", None
        older = bool(src_mt is not None and rmt is not None and rmt < src_mt)
        rows.append(dict(
            referenced_file=ref, exists=os.path.exists(ref), ref_mtime=iso(rmt),
            apparent_source=src_path, source_kind=src_kind, source_mtime=iso(src_mt),
            referenced_older_than_source=older))
    os.makedirs("results", exist_ok=True)
    with open("results/figure_provenance_audit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    flagged = [r for r in rows if r["referenced_older_than_source"]]
    print(f"audited {len(rows)} figures/ files; {len(flagged)} flagged (referenced older than apparent source)\n")
    print(f"{'referenced_file':45s} {'ref_mtime':20s} {'source_kind':14s} {'source_mtime':20s}  source")
    for r in flagged:
        print(f"{r['referenced_file']:45s} {r['ref_mtime']:20s} {r['source_kind']:14s} {r['source_mtime']:20s}  {r['apparent_source']}")
    print("\nwrote results/figure_provenance_audit.csv")


if __name__ == "__main__":
    main()
