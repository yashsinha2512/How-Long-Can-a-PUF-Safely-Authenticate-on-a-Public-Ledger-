"""Added after adversarial re-check: structure-aware product-of-tanh attacker (exp_xorattack.fit) on the confirmatory PUFs of exp_confirm.py
(same seeds and split), noise-free labels, k = 2. usage: python exp_confirm_tanh.py <n> <n_pufs> <seed0> m1,m2,..."""
import sys, json, numpy as np
from puflib import *
from exp_xorattack import fit, feat
n, NP, seed0 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); ms = [int(v) for v in sys.argv[4].split(",")]
K = 2; res = {"n": n, "k": K, "ms": ms, "acc": {str(m): [] for m in ms}}
for i in range(NP):
    for m in ms:
        rng = np.random.default_rng(seed0 + i); puf = XORArbiterPUF(n, K, rng)
        C, y, Ct, yt = split_crps(puf, m, 2000, rng)
        W = fit(feat(C), y.astype(np.float32), K, np.random.default_rng(seed0 + i), 800, 4)
        res["acc"][str(m)].append(float((np.sign(np.tanh(feat(Ct) @ W).prod(1)) == yt).mean()))
json.dump(res, open(os.path.join(OUT, f"confirm_k2_n{n}_tanh.json"), "w"))
print({m: round(float(np.mean(res["acc"][str(m)])), 3) for m in ms})
