# Extracted from the analysis notebook (cell 57). Run from code/: PUF_OUT=../results python3 analyze_headroom.py
import os; os.chdir(os.environ.get('PUF_OUT','../results'))
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
rng=np.random.default_rng(5); rows=[]
for k in (2,3):
    d=json.load(open(f'headroom_k{k}_n8.json'))
    print('k',k,'chosen:',{m:v for m,v in d['chosen'].items()})
    for m in ('40','80','120'):
        A={mo:np.array(d['acc'][mo][m]) for mo in d['acc']}
        best_cl=max(['LR','SVM-RBF','MLP'],key=lambda x:A[x].mean())
        for q in ('Q-kernel SVM','VQC'):
            diff=A[q]-A[best_cl]; bs=[rng.choice(diff,len(diff)).mean() for _ in range(5000)]
            p=wilcoxon(diff).pvalue if np.any(diff!=0) else 1.0
            rows.append((k,int(m),*(round(float(A[x].mean()),3) for x in ['LR','SVM-RBF','MLP','Q-kernel SVM','VQC']),best_cl,q,round(float(diff.mean()),3),*np.percentile(bs,[2.5,97.5]).round(3),int((diff>0).sum()),round(float(p),4)))
df=pd.DataFrame(rows,columns=['k','m','LR','SVM-RBF','MLP','Q-kernel','VQC','best classical','quantum model','diff vs best classical','ci_lo','ci_hi','quantum wins (of 10)','Wilcoxon p'])
pd.set_option('display.width',260); print(df.to_string(index=False)); df.to_csv('headroom_table.csv',index=False)
