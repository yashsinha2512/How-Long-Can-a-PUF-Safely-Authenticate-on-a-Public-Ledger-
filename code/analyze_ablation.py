# Extracted from the analysis notebook (cell 69). Run from code/: PUF_OUT=../results python3 analyze_ablation.py
import os; os.chdir(os.environ.get('PUF_OUT','../results'))
import json, numpy as np
R=''
a=json.load(open(R+'ablate_vqc_a0.2_n10.json'))
lr=np.array(a['LR'])
rng=np.random.default_rng(2)
print('LR mean %.3f'%lr.mean(), 'per PUF', np.round(lr,3).tolist())
rows=[]
for k,lab in [('L3_steps120','VQC, 3 layers, 120 steps'),('L3_steps400','VQC, 3 layers, 400 steps'),('L6_steps120','VQC, 6 layers, 120 steps'),('L6_steps400','VQC, 6 layers, 400 steps')]:
    v=np.array(a[k]); d=v-lr
    bs=[d[rng.integers(0,10,10)].mean() for _ in range(4000)]
    lo,hi=np.percentile(bs,[2.5,97.5])
    print(lab,'mean %.3f'%v.mean(),'diff %.3f [%.3f, %.3f]'%(d.mean(),lo,hi),'wins',int((d>0).sum()), 'per PUF',np.round(v,3).tolist())

