# Extracted from the analysis notebook (cell 44). Run from code/: PUF_OUT=../results python3 analyze_sensitivity.py
import os; os.chdir(os.environ.get('PUF_OUT','../results'))
import json, numpy as np, pandas as pd
from scipy.stats import binom
d=json.load(open('sensitivity.json')); B,TH=64,0.15
pimp=lambda e: binom.cdf(int(np.floor(TH*B)),B,np.clip(e,0,1))
rng=np.random.default_rng(3)
def ci(x):
    x=np.asarray(x,float); m=[rng.choice(x,len(x)).mean() for _ in range(3000)]; return x.mean(),*np.percentile(m,[2.5,97.5])
rows=[]
for v,o in d.items():
    te=np.array(o['true_err']); lcb=np.array(o['lcb']); N,S=te.shape
    risk=pimp(te); mean_risk=risk.mean(0)
    brk=next((s for s in range(S) if mean_risk[s]>=0.5),None)
    def served(c): return np.array([next((j for j in range(S) if not c[i,j]),S) for i in range(N)])
    orc=served(risk<=0.05); mon=served(pimp(lcb)<=0.05)
    rows.append((v,*mean_risk[[1,2,3,4,6,8]].round(3),brk,orc.mean(),mon.mean(),(mon>orc).mean()))
df=pd.DataFrame(rows,columns=['variant','P_imp s=1','s=2','s=3','s=4','s=6','s=8','break(mean P_imp>=.5)','oracle sessions (rho 5%)','monitor sessions','monitor unsafe frac'])
pd.set_option('display.width',250); print(df.to_string(index=False))
df.to_csv('sensitivity_table.csv',index=False)
