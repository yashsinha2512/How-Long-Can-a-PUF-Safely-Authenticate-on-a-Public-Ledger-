"""Model-based attack on k-XOR arbiter PUFs (product-of-tanh model, full-batch Adam, random restarts), review R2-1/R2-5:
how many ledger CRPs does a stronger, structure-aware attacker need for k = 2, 3, 4?  Labels carry 5% iid flips; test labels are clean.
usage: python exp_xorattack.py <n> <k> <n_pufs> <restarts> <steps> m1,m2,..."""
import sys, json, time, numpy as np
from puflib import *
ETA = 0.05
feat = lambda C: np.hstack([parity_features(C), np.ones((len(C), 1))]).astype(np.float32)

def fit(X, y, k, rng, steps, restarts, lr=0.03):
    best = (np.inf, None); m = len(X)
    for r in range(restarts):
        W = rng.normal(0, 0.1, size=(X.shape[1], k)).astype(np.float32); M = np.zeros_like(W); V = np.zeros_like(W)
        for t in range(1, steps + 1):
            T = np.tanh(X @ W); P = T.prod(1); err = P - y
            G = np.empty_like(T)
            for j in range(k): G[:, j] = np.prod(np.delete(T, j, axis=1), axis=1) * (1 - T[:, j] ** 2)
            grad = X.T @ (2 * err[:, None] * G / m)
            M = 0.9 * M + 0.1 * grad; V = 0.999 * V + 0.001 * grad ** 2
            W -= lr * (M / (1 - 0.9 ** t)) / (np.sqrt(V / (1 - 0.999 ** t)) + 1e-8)
        loss = float(np.mean((np.tanh(X @ W).prod(1) - y) ** 2))
        if loss < best[0]: best = (loss, W.copy())
    return best[1]

if __name__ == "__main__":
    n, k, npufs, restarts, steps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    ms = [int(v) for v in sys.argv[6].split(",")]; out = {"n": n, "k": k, "ms": ms, "acc": {str(m): [] for m in ms}}; t0 = time.time()
    for i in range(npufs):
        rng = np.random.default_rng(540000 + 1000 * k + i); puf = XORArbiterPUF(n, k, rng)
        Call = unique_challenges(n, max(ms) + 5000, rng); Ct = Call[max(ms):]; yt = puf.responses(Ct); Xt = feat(Ct)
        yall = puf.responses(Call[:max(ms)], ETA, rng); Xall = feat(Call[:max(ms)])
        for m in ms:
            W = fit(Xall[:m], yall[:m].astype(np.float32), k, rng, steps, restarts)
            out["acc"][str(m)].append(float((np.sign(np.tanh(Xt @ W).prod(1)) == yt).mean()))
        print(n, k, "puf", i, {m: round(out["acc"][str(m)][-1], 3) for m in ms}, round(time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(OUT, f"xorattack_n{n}_k{k}.json"), "w"))
