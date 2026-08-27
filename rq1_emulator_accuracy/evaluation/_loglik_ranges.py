"""(a) simulator log-lik range over the wave-1 10k LHS training pool
       (data/lhs_train_sim{S}_n10000.csv col 'log_likelihood', switched/bc75907).
(b) simulator log-lik range over the full post-burn-in inherited Blake draws
       (josh_ref cache real_logpost, evaluated under bc75907), loglik =
       real_logpost - analytic logprior, prior identical to _s2_build_test_design.py:67.
no simulator (analytic prior only), no refit. writes results/loglik_ranges.csv."""
import sys; sys.path.insert(0,"CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0,"CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS
RC="results/stage3_emulator_mcmc/ref_cache"
lp=PROBABILISTIC_MODEL_CLASS(model,None,None,PRIORS); names=lp.get_param_names()
def logprior(theta): return float(np.atleast_1d(lp.param_array_to_dict(theta)[0])[0])
rows=[]
for S in (74,58,2):
    pool=pd.read_csv(f"data/lhs_train_sim{S}_n10000.csv")["log_likelihood"].to_numpy(np.float64)
    z=np.load(f"{RC}/josh_ref_sim{S}.npz",allow_pickle=True); X=z["X"]; lpost=z["real_logpost"]
    lprior=np.asarray(Parallel(n_jobs=4)(delayed(logprior)(t) for t in X)); ll=lpost-lprior
    rows.append(dict(sim=S, a_n=len(pool), a_min=float(pool.min()), a_max=float(pool.max()),
                     a_range=float(pool.max()-pool.min()),
                     b_n=int(len(X)), b_min=float(ll.min()), b_max=float(ll.max()),
                     b_range=float(ll.max()-ll.min())))
    print(f"sim{S}: (a) n={len(pool)} range={pool.max()-pool.min():.3f} [{pool.min():.3f},{pool.max():.3f}]  "
          f"(b) n={len(X)} range={ll.max()-ll.min():.3f} [{ll.min():.3f},{ll.max():.3f}]",flush=True)
pd.DataFrame(rows).to_csv("results/loglik_ranges.csv",index=False)
print("wrote results/loglik_ranges.csv",flush=True)
