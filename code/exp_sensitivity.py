"""Sensitivity of the lifecycle result to simulator choices (review R2-5).
Central cell n=64, b=64, theta=0.15, 40 PUFs per variant, ledger of up to 16 sessions, same attacker/monitor machinery as exp_closedloop.py.
Variants: iid label flips (paper default), no noise, margin-dependent noise (Gaussian noise on the delay difference, same mean flip rate 5%),
correlated stage weights (MA(1), adjacent correlation 0.5), response bias (P(r=+1) ~ 0.70), and all three together.
usage: python exp_sensitivity.py <n_pufs>"""
import sys, json, time, numpy as np
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from puflib import parity_features, unique_challenges, OUT
import os
import warnings; warnings.filterwarnings("ignore")
N, B, THETA, ETA, SMAX, NTEST, NPOOL = 64, 64, 0.15, 0.05, 16, 4000, 600
feat = lambda C: np.hstack([parity_features(C), np.ones((len(C), 1))])
pimp = lambda e, b=B, th=THETA: binom.cdf(int(np.floor(th * b)), b, np.clip(e, 0, 1))
def denoise(e, eta): return np.clip((e - eta) / (1 - 2 * eta), 0, 0.5)

class Device:
    def __init__(self, rng, noise, corr, bias):
        a = rng.normal(0, 1, N + 2)
        self.w = ((a[1:N + 2] + a[:N + 1]) / np.sqrt(2)) if corr else rng.normal(0, 1, N + 1)
        self.noise = noise; self.eta = ETA if noise != "none" else 0.0
        nrm = np.linalg.norm(self.w)
        self.c = 0.52 * nrm if bias else 0.0                     # offset: P(r=+1) ~ 0.70
        self.sig = nrm * np.tan(np.pi * ETA) if noise == "margin" else 0.0   # E[flip] = arctan(sig/||w||)/pi = ETA
    def d(self, C): return feat(C) @ self.w + self.c
    def clean(self, C): return np.where(self.d(C) > 0, 1, -1)
    def noisy(self, C, rng):
        if self.noise == "none": return self.clean(C)
        if self.noise == "margin": return np.where(self.d(C) + self.sig * rng.normal(size=len(C)) > 0, 1, -1)
        r = self.clean(C); return np.where(rng.random(len(C)) < ETA, -r, r)

def run(name, noise, corr, bias, n_pufs, seed0):
    te_all, lcb_all = [], []
    for i in range(n_pufs):
        rng = np.random.default_rng(seed0 + i); dev = Device(rng, noise, corr, bias)
        Call = unique_challenges(N, SMAX * B + NTEST + NPOOL, rng)
        C, Cp, Ct = Call[:SMAX * B], Call[SMAX * B:SMAX * B + NPOOL], Call[SMAX * B + NPOOL:]
        y, yp, yt = dev.noisy(C, rng), dev.noisy(Cp, rng), dev.clean(Ct)
        X, Xp, Xt = feat(C), feat(Cp), feat(Ct)
        te, lcb = [0.5], [0.5]
        for s in range(1, SMAX + 1):
            m = s * B; yy = y[:m]
            if len(set(yy)) < 2: te.append(0.5); lcb.append(0.5); continue
            ms = [LogisticRegression(C=c, max_iter=2000, fit_intercept=False).fit(X[:m], yy) for c in (1e3, 0.1)]
            te.append(float(min((mm.predict(Xt) != yt).mean() for mm in ms)))
            ls = []
            for mm in ms:
                eo = (mm.predict(Xp) != yp).mean(); eh = denoise(eo, dev.eta)
                se = np.sqrt(max(eo * (1 - eo), 1e-4) / NPOOL) / (1 - 2 * dev.eta); ls.append(max(eh - 1.645 * se, 0.0))
            lcb.append(min(ls))
        te_all.append(te); lcb_all.append(lcb)
    return np.array(te_all), np.array(lcb_all)

if __name__ == "__main__":
    k = int(sys.argv[1]); t0 = time.time(); out = {}
    V = [("iid_noise", "iid", 0, 0), ("no_noise", "none", 0, 0), ("margin_noise", "margin", 0, 0),
         ("correlated_weights", "iid", 1, 0), ("response_bias", "iid", 0, 1), ("margin+corr+bias", "margin", 1, 1)]
    for j, (name, noise, corr, bias) in enumerate(V):
        te, lcb = run(name, noise, corr, bias, k, 800000 + 1000 * j)
        out[name] = {"true_err": te.tolist(), "lcb": lcb.tolist()}
        print(name, round(time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(OUT, "sensitivity.json"), "w"))
