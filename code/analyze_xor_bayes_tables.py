# Extracted from the analysis notebook (cell 73). Run from code/: PUF_OUT=../results python3 analyze_xor_bayes_tables.py
import os; os.chdir(os.environ.get('PUF_OUT','../results'))
import json, glob, numpy as np
R=''
print("XOR attacker (acc mean over PUFs; n PUFs)")
for f in sorted(glob.glob(R+'xorattack_*.json')):
    x=json.load(open(f))
    print('n=%d k=%d'%(x['n'],x['k']), '; '.join('%s: %.3f (%d)'%(m,np.mean(x['acc'][m]),len(x['acc'][m])) for m in x['acc']),
          '| per-PUF min', {m:round(min(x['acc'][m]),3) for m in x['acc']})
print()
rng=np.random.default_rng(2)
print("Bayes vs LR")
for f in sorted(glob.glob(R+'bayes_n*_m*.json')):
    x=json.load(open(f)); b=np.array(x['bayes']); l=np.array(x['lr']); d=b-l
    bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(4000)]
    print('n=%d m=%d'%(x['n'],x['m']),'Bayes %.4f LR %.4f diff %.4f [%.4f, %.4f] N=%d, LR>Bayes on %d'%(b.mean(),l.mean(),d.mean(),*np.percentile(bs,[2.5,97.5]),len(d),(d<0).sum()))

