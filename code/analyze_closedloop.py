# Extracted from the analysis notebook (cell 32). Run from code/: PUF_OUT=../results python3 analyze_closedloop.py
import os; os.chdir(os.environ.get('PUF_OUT','../results'))
import json, numpy as np, pandas as pd
from scipy.stats import binom
R='.'
cells=[(64,64,0.15),(64,32,0.15),(64,128,0.15),(128,64,0.15),(128,128,0.15),(64,64,0.10),(128,32,0.15)]
def pimp(e,b,th): return binom.cdf(int(np.floor(th*b)),b,np.clip(e,0,1))
rng=np.random.default_rng(2)
def ci(x,B=4000):
    x=np.asarray(x,float); m=[rng.choice(x,len(x)).mean() for _ in range(B)]; return x.mean(),*np.percentile(m,[2.5,97.5])
rows=[]
for n,b,th in cells:
    d=json.load(open(f'{R}/closedloop_n{n}_b{b}_t{th}.json')); te=np.array(d['true_err']); est=np.array([[[list(p) for p in s] for s in row] for row in d['mon_est']])  # (N,S,2 models,2)
    N,S=te.shape; risk=pimp(te,b,th)
    eh=est[:,:,:,0]; lcb=est[:,:,:,1]
    def served(c): return np.array([next((j for j in range(S) if not c[i,j]),S) for i in range(N)])
    for rho in (0.05,0.01):
        rot=np.array([[pimp(min((n+1)/(2*max(s*b,1)),0.5),b,th)<=rho for s in range(S)]]*N)
        pols={'oracle':risk<=rho,
              'EAL, lower bound, library {C=1e3}':pimp(lcb[:,:,0],b,th)<=rho,
              'EAL, lower bound, library {C=1e3, C=0.1}':pimp(lcb.min(2),b,th)<=rho,
              'EAL, point estimate, library {C=1e3, C=0.1}':pimp(eh.min(2),b,th)<=rho,
              'rule (n+1)/(2m)':rot,'fixed K=2':np.array([[s<2 for s in range(S)]]*N),'fixed K=4':np.array([[s<4 for s in range(S)]]*N),
              'fixed K=8':np.array([[s<8 for s in range(S)]]*N),'no retirement':np.ones((N,S),bool)}
        orc=served(pols['oracle'])
        for name,c in pols.items():
            sv=served(c); unsafe=sv>orc
            worst=np.array([risk[i,:sv[i]].max() if sv[i]>0 else 0 for i in range(N)])
            u=ci(unsafe); rows.append((n,b,th,rho,name,sv.mean(),u[0],u[1],u[2],worst.mean(),np.maximum(orc-sv,0).mean(),orc.mean()))
df=pd.DataFrame(rows,columns=['n','b','theta','rho','policy','served','unsafe','u_lo','u_hi','worst_risk','lost','oracle'])
df.to_csv(f'{R}/closedloop_policy_table.csv',index=False)
pd.set_option('display.width',220); pd.set_option('display.max_rows',500)
print(df[(df.n==64)&(df.b==64)&(df.theta==0.15)].round(3).drop(columns=['n','b','theta']).to_string(index=False))
agg=df.groupby(['rho','policy']).agg(served=('served','mean'),oracle=('oracle','mean'),unsafe=('unsafe','mean'),lost=('lost','mean'),worst=('worst_risk','mean'),max_unsafe=('unsafe','max')).round(3)
print(agg.to_string())
