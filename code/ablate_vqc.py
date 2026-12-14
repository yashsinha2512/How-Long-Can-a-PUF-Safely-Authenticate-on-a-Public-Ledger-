"""VQC capacity/optimisation ablation at n=8, m=80 CRPs, 5 fresh PUFs (seeds 61000..61004), disjoint test set (remaining 176 challenges).
Tests whether the stall of the VQC is a depth or training-budget limit of the reported configuration."""
import json, sys, time, numpy as np
from exp_quantum import *
# usage: python ablate_vqc.py <alpha> <n_pufs>   (paper: alpha=0.2, n_pufs=10; round-1 run used 0.4 and 5 PUFs)
ALPHA=float(sys.argv[1]) if len(sys.argv)>1 else 0.2; NP=int(sys.argv[2]) if len(sys.argv)>2 else 10
CONF=[(3,120),(3,400),(6,120),(6,400)]; res={}; t0=time.time()
data=[]
for s in range(NP):
    rng=np.random.default_rng(61000+s); puf=XORArbiterPUF(8,1,rng)
    C,y,Ct,yt=split_crps(puf,80,2000,rng); data.append((feats(Ct),yt,feats(C),y))
lr=[float((LogisticRegression(C=1e3,max_iter=2000,fit_intercept=False).fit(np.hstack([X,np.ones((80,1))]),y).predict(np.hstack([Xt,np.ones((len(Xt),1))]))==yt).mean()) for Xt,yt,X,y in data]
res["LR"]=lr; print("LR",np.round(np.mean(lr),3),flush=True)
for L,steps in CONF:
    circ=make_vqc(8,L,ALPHA); accs=[]
    for s,(Xt,yt,X,y) in enumerate(data):
        w,sb=train_vqc(circ,X,y.astype(float),8,L,steps,0.08,s)
        accs.append(float((vqc_predict(circ,w,sb,Xt)==yt).mean()))
    res[f"L{L}_steps{steps}"]=accs; print(L,steps,np.round(np.mean(accs),3),round(time.time()-t0),flush=True)
json.dump(res,open(os.path.join(OUT,f"ablate_vqc_a{ALPHA}_n{NP}.json"),"w"))
