"""Post-review re-analyses from stored result files (no new simulation).
Prints: bootstrap interval for the error-law constant c; interpolated noise-free break points
versus Equation (11); effective c by CRPs per parameter; extra closed-loop baselines."""
import json, glob, numpy as np
from scipy.stats import binom
from scipy.optimize import brentq
import os
R = os.environ.get('PUF_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')) + '/'
b, t = 64, 9
# (1) c with bootstrap over PUFs
d = json.load(open(R + 'classical_lr.json')); rng = np.random.default_rng(12345)
cells = [(n, int(m), 1 - np.array(v)) for n in (16, 32, 64) for m, v in d[f'lr_n{n}_k1'].items() if int(m) >= 4 * (n + 1)]
c = np.mean([e.mean() * m / (n + 1) for n, m, e in cells])
bs = [np.mean([e[rng.integers(0, len(e), len(e))].mean() * m / (n + 1) for n, m, e in cells]) for _ in range(4000)]
print('c', round(c, 4), 'boot95', np.percentile(bs, [2.5, 97.5]).round(4), 'cells', len(cells))
for n in (16, 32, 64, 128):
    for m, v in d[f'lr_n{n}_k1'].items():
        m = int(m)
        if m / (n + 1) >= 2: print('c_eff n', n, 'm', m, 'alpha', round(m / (n + 1), 1), round((1 - np.array(v)).mean() * m / (n + 1), 3))
# (2) interpolated break points
nl = json.load(open(R + 'lifecycle_noiseless.json')); S = np.array(nl['sessions'])
es = brentq(lambda e: binom.cdf(t, b, e) - .5, .01, .5)
rng = np.random.default_rng(7)
for n in (16, 32, 64, 128):
    P = binom.cdf(t, b, np.clip(np.array(nl['err'][f'n{n}_b64']), 0, 1)); mp = P.mean(0)
    def cross(mp):
        i = np.argmax(mp >= .5)
        return np.nan if i == 0 else S[i-1] + (.5 - mp[i-1]) * (S[i] - S[i-1]) / (mp[i] - mp[i-1])
    bsx = [cross(P[rng.integers(0, len(P), len(P))].mean(0)) for _ in range(2000)]
    print('n', n, 'interp', round(cross(mp), 2), 'boot95', np.nanpercentile(bsx, [2.5, 97.5]).round(2) if not np.isnan(cross(mp)) else 'below first grid point', 'Eq11', round(c * (n + 1) / es / b, 2), 'mean pi at s=1', round(mp[0], 3))
# (3) closed-loop baselines
cl = [json.load(open(f)) for f in sorted(glob.glob(R + 'closedloop_n*_t*.json'))]
risk = lambda E, bb, th: binom.cdf(int(np.floor(th * bb)), bb, np.clip(E, 0, 1))
def evalp(Kf, rho):
    sv, un, orc = [], [], []
    for x in cl:
        Rk = risk(np.array(x['true_err']), x['b'], x['theta']); K = min(Kf(x, rho), Rk.shape[1])
        un.append((Rk[:, :K] > rho).any(1)); sv.append(K)
        orc.append(np.mean([np.argmax(r > rho) if (r > rho).any() else len(r) for r in Rk]))
    return np.mean(sv), np.concatenate(un).mean(), np.mean(orc)
def Klaw(cp):
    def f(x, rho):
        s = 0
        while s < 60 and binom.cdf(int(np.floor(x['theta'] * x['b'])), x['b'], min(1, cp * (x['n'] + 1) / ((s + 1) * x['b']))) <= rho: s += 1
        return s + 1
    return f
def Kcal(x, rho, lim=.05):
    Rk = risk(np.array(x['true_err']), x['b'], x['theta']); best = 1
    for K in range(1, Rk.shape[1] + 1):
        if (Rk[:, :K] > rho).any(1).mean() <= lim: best = K
    return best
for rho in (.05, .01):
    for nm, f in [('fixed 2', lambda x, r: 2), ('Eq10 c=.439', Klaw(.439)), ('Eq10 c=.6', Klaw(.6)), ('hindsight-calibrated K', Kcal)]:
        s, u, o = evalp(f, rho); print(rho, nm, 'served', round(s, 2), 'oracle', round(o, 2), 'unsafe', round(u, 3))
