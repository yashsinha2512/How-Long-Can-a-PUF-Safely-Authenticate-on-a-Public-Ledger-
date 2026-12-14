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
cells={16:2,32:5,64:8,128:11}     # cell index of (n, b=64) in exp_lifecycle.py
for n in [16,32,64,128]:
    res[f"n{n}_b64"] = run(n,64,0.0,40,400000+1000*cells[n]).tolist()
    print(n,round(time.time()-t0),flush=True)
json.dump({"sessions":SESS,"eta":0.0,"err":res}, open(os.path.join(OUT,"lifecycle_noiseless.json"),"w"))
