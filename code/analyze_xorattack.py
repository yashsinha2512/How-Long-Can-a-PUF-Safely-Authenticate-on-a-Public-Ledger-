# Extracted from the analysis notebook (cell 55). Run from code/: PUF_OUT=../results python3 analyze_xorattack.py
import os; os.chdir(os.environ.get('PUF_OUT','../results'))
import json, numpy as np
rows=[]
for n,k in [(32,2),(32,3),(32,4),(64,2),(64,3)]:
    d=json.load(open(f'xorattack_n{n}_k{k}.json'))
    print(f'n={n} k={k}:', {m:(round(float(np.mean(v)),3), round(float(np.min(v)),3)) for m,v in d['acc'].items()}, f'(mean, min over {len(list(d["acc"].values())[0])} PUFs)')
# sessions at b=64 for mean accuracy 0.86 (P_imp~0.5 at theta=0.15) by log-linear interpolation on error
from scipy.stats import binom
print('P_imp(eps=0.14,b=64,t=9)=',round(binom.cdf(9,64,0.14),3),' P_imp(eps=0.10)=',round(binom.cdf(9,64,0.10),3))
