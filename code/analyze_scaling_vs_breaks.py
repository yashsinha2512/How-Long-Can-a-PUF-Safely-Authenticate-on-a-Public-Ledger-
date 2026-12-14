# Extracted from the analysis notebook (cell 7). Run from code/: PUF_OUT=../results python3 analyze_scaling_vs_breaks.py
import os; os.chdir(os.environ.get('PUF_OUT','../results'))
import numpy as np, json
from scipy.stats import binom
nl=json.load(open('lifecycle_noiseless.json')); S=np.array(nl['sessions'])
lc=json.load(open('lifecycle.json'))
c=0.439
def pimp(eps,b,theta): return binom.cdf(int(np.floor(theta*b)),b,eps)
def first(arr,thr): 
    idx=np.where(arr>=thr)[0]; return int(S[idx[0]]) if len(idx) else None
print('noise-free: measured vs scaling-law break (mean P_imp>=0.5), b=64, theta=0.15')
for n in [16,32,64,128]:
    E=np.array(nl['err'][f'n{n}_b64'])        # (inst, sessions)
    meas=pimp(E,64,0.15).mean(0)
    pred=pimp(np.minimum(c*(n+1)/(S*64),0.5),64,0.15)
    print(n,'measured',first(meas,0.5),'pred',first(pred,0.5),'| P_imp at s=1..4 meas',meas[:4].round(3),'pred',pred[:4].round(3))
# S(rho) map from the scaling law: largest s with P_imp(s) <= rho, session s is attacked with s-1 sessions on ledger
def S_rho(n,b,theta,rho,c=c):
    s=0
    while True:
        m=s*b   # sessions already on ledger when session s+1 is attacked
        eps=0.5 if m==0 else min(c*(n+1)/m,0.5)
        if pimp(eps,b,theta)>rho: return s   # s sessions can safely be served after which (s+1)th is unsafe
        s+=1
        if s>5000: return s
import itertools
print('\nSessions that can be served before the next session exceeds rho (law, noise-free labels):')
for theta in [0.10,0.15,0.25]:
  for b in [32,64,128,256]:
    print('theta',theta,'b',b,{n:[S_rho(n,b,theta,r) for r in (0.05,0.01,0.001)] for n in (64,128)})

