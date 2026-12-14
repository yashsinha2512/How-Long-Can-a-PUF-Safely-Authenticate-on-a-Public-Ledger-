"""Closed-loop evaluation of retirement policies (response to review R2-3).
For each simulated arbiter PUF the ledger grows by one session of b noisy CRPs at a time.  Before session s+1
a policy decides to serve or retire, seeing only what a verifier sees: the public ledger (s*b noisy CRPs) and a
private pool of noisy CRPs.  The realised risk of session s+1 is P_imp of the STRONGEST attacker we run
(min test error of LR C=1e3 and LR C=0.1) on clean challenges.  Oracle = retire before the first session whose realised risk > rho.
usage: python exp_closedloop.py <cell_index> <n> <b> <theta> <n_pufs>"""
import sys, json, time, numpy as np
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from puflib import *
import warnings; warnings.filterwarnings("ignore")
ETA = 0.05; SMAX = 16; NTEST = 4000; NPOOL = 600; RHOS = (0.05, 0.01)
feat = lambda C: np.hstack([parity_features(C), np.ones((len(C), 1))])

def pimp(eps, b, theta): return binom.cdf(int(np.floor(theta * b)), b, np.clip(eps, 0, 1))
def denoise(e_obs, eta): return np.clip((e_obs - eta) / (1 - 2 * eta), 0, 0.5)

def run(cell, n, b, theta, n_pufs):
    seed0 = 700000 + 1000 * cell
    out = {"n": n, "b": b, "theta": theta, "eta": ETA, "smax": SMAX, "sessions": list(range(0, SMAX + 1)),
           "true_err": [], "mon_est": []}
    for i in range(n_pufs):
        rng = np.random.default_rng(seed0 + i)
        puf = XORArbiterPUF(n, 1, rng)
        C, y, Ct, yt = split_crps(puf, SMAX * b, NTEST + NPOOL, rng, noise=ETA)
        Cpool, ypool = Ct[:NPOOL], np.where(rng.random(NPOOL) < ETA, -yt[:NPOOL], yt[:NPOOL])   # verifier's private pool, noisy labels
        Ct, yt = Ct[NPOOL:], yt[NPOOL:]
        X, Xt, Xp = feat(C), feat(Ct), feat(Cpool)
        te, me, mu = [0.5], [[(0.5, 0.5), (0.5, 0.5)]], [None]               # s = 0: nothing on the ledger
        for s in range(1, SMAX + 1):
            m = s * b; yy = y[:m]
            if len(set(yy)) < 2: te.append(0.5); me.append([(0.5, 0.5), (0.5, 0.5)]); mu.append(None); continue
            a = LogisticRegression(C=1e3, max_iter=2000, fit_intercept=False).fit(X[:m], yy)
            a2 = LogisticRegression(C=0.1, max_iter=2000, fit_intercept=False).fit(X[:m], yy)
            e1 = (a.predict(Xt) != yt).mean(); e2 = (a2.predict(Xt) != yt).mean()
            te.append(float(min(e1, e2)))                                   # realised error of the strongest attacker we run
            # verifier-side estimates of the attacker's error on its private noisy pool, for each attacker in its library
            # NOTE: P_imp = Pr[Bin(b, eps) <= t] DEcreases with eps, so the conservative bound on eps is a LOWER bound.
            ests = []
            for mdl in (a, a2):
                eo = (mdl.predict(Xp) != ypool).mean()
                eh = denoise(eo, ETA); se = np.sqrt(max(eo * (1 - eo), 1e-4) / NPOOL) / (1 - 2 * ETA)
                ests.append((float(eh), float(max(eh - 1.645 * se, 0.0))))
            me.append(ests); mu.append(None)
        out["true_err"].append(te); out["mon_est"].append(me)
    return out

if __name__ == "__main__":
    cell, n, b, theta, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    t0 = time.time(); o = run(cell, n, b, theta, k)
    json.dump(o, open(os.path.join(OUT, f"closedloop_n{n}_b{b}_t{theta}.json"), "w"))
    print("done", n, b, theta, round(time.time() - t0), flush=True)
