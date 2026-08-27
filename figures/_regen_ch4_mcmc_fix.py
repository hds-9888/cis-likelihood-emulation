"""regenerate only the burn-in-affected chapter-4 exhibits after the burn fix:
table 4.1 (NN rows), table 4.2, convergence_by_parameter outputs, and the NN
marginal/trace figures; refresh chapter4_numbers.md. does not touch figs 4.1/4.2,
the KL figure/table, or the GP drift check -- those were unaffected by the override.

then verify table 4.1's NN rows agree with results/nn_es3000/mcmc_comparison.csv
(the correct _s4_es_diag figures) on max R-hat and min bulk ESS for all three runs.
"""
import sys
sys.path.insert(0, "CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0, "CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import _regen_ch4_es as G


def main():
    G.tables_41_42()          # table 4.1 + table 4.2 (now burn-corrected)
    G.numbers_md()            # refresh numbers file (MCMC section sources mcmc_comparison.csv)
    G.nn_marginals_traces()   # marginal/trace figs + convergence_by_parameter (default burn=500k)

    # verification: table 4.1 NN rows vs mcmc_comparison.csv
    t41 = pd.read_csv(f"{G.OUT}/table_41_convergence_nn_es.csv")
    mc = pd.read_csv(f"{G.ESD}/mcmc_comparison.csv")
    rows, ok = [], True
    for _, r in t41.iterrows():
        sim = int(r["sim"])
        m = mc[mc["sim"] == sim].iloc[0]
        d_rhat = abs(float(r["max_rhat"]) - float(m["max_rhat_es"]))
        d_ess = abs(float(r["min_ess_bulk"]) - float(m["min_ess_bulk_es"]))
        agree = (d_rhat < 1e-3) and (d_ess < 1.0)
        ok = ok and agree
        rows.append(dict(sim=sim, rep=int(r["rep"]),
                         table41_max_rhat=round(float(r["max_rhat"]), 4),
                         mcmc_max_rhat_es=round(float(m["max_rhat_es"]), 4), d_rhat=round(d_rhat, 6),
                         table41_min_ess_bulk=round(float(r["min_ess_bulk"]), 1),
                         mcmc_min_ess_bulk_es=round(float(m["min_ess_bulk_es"]), 1), d_ess=round(d_ess, 3),
                         agree=agree))
    chk = pd.DataFrame(rows)
    chk.to_csv(f"{G.OUT}/table41_vs_mcmc_comparison_check.csv", index=False)
    print("\n=== Table 4.1 NN rows vs mcmc_comparison.csv (max R-hat, min bulk ESS) ===", flush=True)
    print(chk.to_string(index=False), flush=True)
    print("\nVERIFICATION: " + ("ALL AGREE" if ok else "*** DISAGREE -- STOP ***"), flush=True)


if __name__ == "__main__":
    main()
