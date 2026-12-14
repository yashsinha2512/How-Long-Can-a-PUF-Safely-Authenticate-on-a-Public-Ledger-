# Extracted from the analysis notebook (cell 62). Run from code/: PUF_OUT=../results python3 analyze_confirm_n8.py
import os; os.chdir(os.environ.get('PUF_OUT','../results'))
import json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
rng=np.random.default_rng(11)
def report(n):
    f=f'confirm_k2_n{n}.json'
    if not os.path.exists(f): print('missing',f); return
    d=json.load(open(f)); rows=[]
    for m in d['ms']:
        A={mo:np.array(d['acc'][mo][str(m)]) for mo in d['acc']}
        for c in ('SVM-RBF','MLP','Poly2-SVM'):
            diff=A['Q-kernel SVM']-A[c]; bs=[rng.choice(diff,len(diff)).mean() for _ in range(5000)]
            rows.append((n,m,*(round(float(A[x].mean()),3) for x in ['LR','SVM-RBF','MLP','Poly2-SVM','Q-kernel SVM']),c,round(float(diff.mean()),3),*np.percentile(bs,[2.5,97.5]).round(3),int((diff>0).sum()),len(diff),round(float(wilcoxon(diff).pvalue),4)))
    df=pd.DataFrame(rows,columns=['n','m','LR','SVM-RBF','MLP','Poly2','Qkernel','Qkernel minus','diff','lo','hi','Q wins','N','p'])
    pd.set_option('display.width',250); print(df.to_string(index=False)); return df
d8=report(8); d10=report(10)
if d8 is not None: d8.to_csv('confirm_table_n8.csv',index=False)
