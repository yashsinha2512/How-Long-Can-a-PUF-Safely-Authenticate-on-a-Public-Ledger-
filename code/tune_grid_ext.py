"""Extension of the kernel-scale grid below 0.05 (the best value of tune_grid.py was on the grid edge). Same pilot PUFs."""
import json, numpy as np
from exp_quantum import *
res={}
data=[]
for s in range(3):
    rng=np.random.default_rng(90000+s); puf=XORArbiterPUF(8,1,rng)
    C,y,Ct,yt=split_crps(puf,80,2000,rng); data.append((feats(Ct),yt,feats(C),y))
for g in [0.005,0.01,0.02]:
    accs=[]
    for (Xt,yt,X,y) in data:
        Q=iqp_states(X,g); Qt=iqp_states(Xt,g)
        accs.append(float((SVC(kernel="precomputed",C=10).fit(qkernel(Q,Q),y).predict(qkernel(Qt,Q))==yt).mean()))
    res[str(g)]=accs; print("gamma",g,np.round(np.mean(accs),3),flush=True)
json.dump(res,open(os.path.join(OUT,"tune_grid_ext.json"),"w"))
