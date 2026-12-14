"""Bayes-optimal accuracy for noise-free arbiter PUFs under the N(0,I) weight prior, by hit-and-run sampling of the version space (review R2-2).
Bayes rule for 0-1 loss = posterior majority vote of the sign of w.phi(x).  Compared with logistic regression on the same train/test split.
usage: python exp_bayes.py <n> <m> <n_pufs> <seed0>"""
import sys, json, numpy as np
from scipy.stats import truncnorm
from sklearn.linear_model import LogisticRegression
from puflib import *
feat = lambda C: np.hstack([parity_features(C), np.ones((len(C), 1))])
def sample_cone(A, w0, rng, burn=1000, keep=2000, thin=3):
    """Samples w ~ N(0,I) restricted to {A w > 0}, hit-and-run started at feasible w0."""
    w = w0.copy(); d = len(w); out = []
    for it in range(burn + keep * thin):
        u = rng.normal(size=d); u /= np.linalg.norm(u)
        Au, Aw = A @ u, A @ w
        pos, neg = Au > 0, Au < 0
        lo = np.max(-Aw[pos] / Au[pos]) if pos.any() else -np.inf
        hi = np.min(-Aw[neg] / Au[neg]) if neg.any() else np.inf
        mu = -w @ u
        t = truncnorm.rvs(lo - mu, hi - mu, loc=mu, scale=1.0, random_state=rng)
        w = w + t * u
        if it >= burn and (it - burn) % thin == 0: out.append(w.copy())
    return np.array(out)
if __name__ == "__main__":
    n, m, k, seed0 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    rows = []
    for i in range(k):
        rng = np.random.default_rng(seed0 + i); puf = XORArbiterPUF(n, 1, rng)
        C, y, Ct, yt = split_crps(puf, m, 2000, rng); X, Xt = feat(C), feat(Ct)
        A = (y[:, None] * X).astype(float)
        W = sample_cone(A, puf.W[0].copy(), rng)
        vote = np.sign((np.sign(Xt @ W.T)).mean(1)); vote[vote == 0] = 1
        bayes = float((vote == yt).mean())
        lr = float((LogisticRegression(C=1e3, max_iter=2000, fit_intercept=False).fit(X, y).predict(Xt) == yt).mean())
        rows.append((bayes, lr)); print(n, m, i, round(bayes, 4), round(lr, 4), flush=True)
    r = np.array(rows); json.dump({"n": n, "m": m, "bayes": r[:, 0].tolist(), "lr": r[:, 1].tolist()}, open(os.path.join(OUT, f"bayes_n{n}_m{m}.json"), "w"))
    print("MEAN bayes %.4f lr %.4f diff %.4f" % (r[:, 0].mean(), r[:, 1].mean(), (r[:, 0] - r[:, 1]).mean()))
