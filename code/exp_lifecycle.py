import json, numpy as np, time
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from puflib import *
import warnings; warnings.filterwarnings("ignore")
def feat(C):
    P = parity_features(C); return np.hstack([P, np.ones((len(C),1))])
SESS = [1,2,3,4,5,6,8,10,12,16,20,24,32,40]
def run(n, b, eta, n_inst, seed0, C_reg=1e3):
    out = np.zeros((n_inst, len(SESS)))   # model error on clean challenges
    for i in range(n_inst):
        rng = np.random.default_rng(seed0+i)
        puf = XORArbiterPUF(n,1,rng)
        C,y,Ct,yt = split_crps(puf, SESS[-1]*b, 10000, rng, noise=eta)   # ledger (noisy labels) and disjoint clean test set
        X = feat(C); Xt = feat(Ct)
        for j,s in enumerate(SESS):
            m = s*b; yy = y[:m]
            if len(set(yy))<2: out[i,j]=0.5; continue
            clf = LogisticRegression(C=C_reg,max_iter=2000,fit_intercept=False).fit(X[:m],yy)
            out[i,j] = (clf.predict(Xt)!=yt).mean()
    return out
res = {}
t0=time.time()
cell = 0
for n in [16,32,64,128]:
    for b in [32,64,128]:
        cell += 1
        res[f"n{n}_b{b}"] = run(n,b,0.05,40,400000+1000*cell).tolist()   # disjoint seed block per cell
        print(n,b,round(time.time()-t0),flush=True)
# attacker-strength sensitivity: stronger L2 regularisation (C = 0.1) at n=64, b=64
res["n64_b64_C0.1"] = run(64,64,0.05,40,400000+1000*8,C_reg=0.1).tolist()   # same PUFs and ledgers as cell (n=64, b=64): paired comparison
json.dump({"sessions":SESS,"eta":0.05,"err":res}, open(os.path.join(OUT,"lifecycle.json"),"w"))
