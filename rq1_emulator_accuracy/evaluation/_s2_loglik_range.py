import sys
sys.path.insert(0,"CIS-seir/sim_study_EoE_fixed"); sys.path.insert(0,"CIS-seir")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from config import PROBABILISTIC_MODEL_CLASS, model, PRIORS
lp = PROBABILISTIC_MODEL_CLASS(model, None, None, PRIORS)
names = lp.get_param_names()
def logprior(t): return float(np.atleast_1d(lp.param_array_to_dict(t)[0])[0])
PB = {74:120807.76, 58:39202.83, 2:25409.28}
out=[]
for S in (74,58,2):
    d = pd.read_csv(f"results/phase3_history_matching/true_lmax_sim{S}_josh.csv")
    X = d[names].to_numpy(float); lpost = d["real_logpost"].to_numpy(float)
    lpr = np.asarray(Parallel(n_jobs=-1)(delayed(logprior)(t) for t in X))
    ll = lpost - lpr
    line=(f"sim {S}: loglik_range(max-min)={float(ll.max()-ll.min()):.1f}  "
          f"logpost_range={float(lpost.max()-lpost.min()):.1f}  "
          f"prior_box_denom={PB[S]:.2f}  loglik[min,max]=[{ll.min():.0f},{ll.max():.0f}]  "
          f"logpost[min,max]=[{lpost.min():.0f},{lpost.max():.0f}]")
    print(line, flush=True); out.append(line)
open("S2_RANGE_DONE.txt","w").write("\n".join(out))
