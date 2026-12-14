"""Hyperparameter grid for the quantum models (pilot PUFs, seeds disjoint from reported runs).
alpha: RY encoding scale (VQC); gamma: IQP feature-map scale (quantum kernel).
n = 8, 80 training CRPs, the remaining 176 challenges as test set, 3 pilot PUFs (seeds 90000..90002)."""
import json, itertools, time, numpy as np
from exp_quantum import *
ALPHAS=[0.1,0.2,0.4,0.8,1.2]; GAMMAS=[0.05,0.1,0.25,0.5,1.0]
res={"vqc":{}, "qk":{}}; t0=time.time()
data=[]
for s in range(3):
    rng=np.random.default_rng(90000+s); puf=XORArbiterPUF(8,1,rng)
    C,y,Ct,yt=split_crps(puf,80,2000,rng); data.append((feats(Ct),yt,feats(C),y))
for a in ALPHAS:
    circ=make_vqc(8,3,a); accs=[]
    for s,(Xt,yt,X,y) in enumerate(data):
        w,sb=train_vqc(circ,X,y.astype(float),8,3,120,0.08,s)
        accs.append(float((vqc_predict(circ,w,sb,Xt)==yt).mean()))
    res["vqc"][str(a)]=accs; print("alpha",a,np.round(np.mean(accs),3),round(time.time()-t0),flush=True)
for g in GAMMAS:
    accs=[]
    for (Xt,yt,X,y) in data:
        Q=iqp_states(X,g); Qt=iqp_states(Xt,g)
        accs.append(float((SVC(kernel="precomputed",C=10).fit(qkernel(Q,Q),y).predict(qkernel(Qt,Q))==yt).mean()))
    res["qk"][str(g)]=accs; print("gamma",g,np.round(np.mean(accs),3),flush=True)
json.dump(res,open(os.path.join(OUT,"tune_grid.json"),"w"))
