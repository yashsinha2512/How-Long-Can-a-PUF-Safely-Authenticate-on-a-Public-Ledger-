import numpy as np

def parity_features(C):
    """C: (m,n) in {0,1}. Returns Phi (m,n) in {-1,+1} with Phi_i = prod_{j>=i}(1-2c_j)."""
    S = 1 - 2*C
    return np.cumprod(S[:, ::-1], axis=1)[:, ::-1]

class XORArbiterPUF:
    def __init__(self, n, k, rng, sigma=1.0):
        self.n, self.k = n, k
        self.W = rng.normal(0, sigma, size=(k, n+1))
    def responses(self, C, noise=0.0, rng=None):
        Phi = parity_features(C)
        Phi1 = np.hstack([Phi, np.ones((len(C),1))])
        d = Phi1 @ self.W.T            # (m,k)
        r = np.prod(np.sign(d), axis=1)  # +-1 ; sign(0)=0 has prob 0
        if noise > 0:
            flip = rng.random(len(C)) < noise
            r = np.where(flip, -r, r)
        return r.astype(int)

def crps(puf, m, rng, noise=0.0):
    C = rng.integers(0, 2, size=(m, puf.n))
    return C, puf.responses(C, noise, rng)

import os
OUT = os.environ.get("PUF_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
os.makedirs(OUT, exist_ok=True)

def unique_challenges(n, k, rng):
    """k distinct challenges in {0,1}^n, uniformly random, in random order."""
    if n <= 22:
        idx = rng.choice(2**n, size=k, replace=False)
        return ((idx[:, None] >> np.arange(n-1, -1, -1)) & 1).astype(int)
    C = np.unique(rng.integers(0, 2, size=(int(k*1.05)+16, n)), axis=0)
    rng.shuffle(C)
    assert len(C) >= k
    return C[:k]

def split_crps(puf, m, ntest, rng, noise=0.0):
    """Disjoint train/test challenge sets. Train labels carry `noise`; test labels are clean.
    ntest is capped at the number of challenges left in the domain (2^n - m) for small n."""
    n = puf.n
    if n <= 22: ntest = min(ntest, 2**n - m)
    C = unique_challenges(n, m + ntest, rng)
    Ctr, Cte = C[:m], C[m:]
    return Ctr, puf.responses(Ctr, noise, rng), Cte, puf.responses(Cte)
