# Extracted from the analysis notebook (cell 5). Run from code/: PUF_OUT=../results python3 analyze_scaling_law_fit.py
import os; os.chdir(os.environ.get('PUF_OUT','../results'))
import numpy as np, json
from scipy.stats import binom
d=json.load(open('classical_lr.json'))
rows=[]
for n in [16,32,64,128]:
    for m,accs in d[f'lr_n{n}_k1'].items():
        m=int(m); e=1-np.array(accs)
        rows.append((n,m,e.mean(),e.mean()*m/(n+1),m/(n+1)))
import pandas as pd
df=pd.DataFrame(rows,columns=['n','m','eps','c','m_per_dim'])
print(df[df.m_per_dim>=4].pivot(index='m',columns='n',values='c').round(3))
fit=df[(df.m_per_dim>=4)&(df.n<128)]
print('c fit on n<=64, m>=4(n+1):', round(fit.c.mean(),3), 'sd', round(fit.c.std(),3))
held=df[(df.m_per_dim>=4)&(df.n==128)]
print('held-out n=128 c mean:', round(held.c.mean(),3))
# prediction of eps for held-out n=128 using c from n<=64
cfit=fit.c.mean()
held=held.assign(pred=cfit*(held.n+1)/held.m)
print(held[['n','m','eps','pred']].round(4).to_string(index=False))
nl=json.load(open('lifecycle_noiseless.json')); print(list(nl.keys()), {k:(np.array(v).shape if not isinstance(v,(int,float)) else v) for k,v in nl.items() if k!='err'})
print(list(nl['err'].keys()) if 'err' in nl else '')

