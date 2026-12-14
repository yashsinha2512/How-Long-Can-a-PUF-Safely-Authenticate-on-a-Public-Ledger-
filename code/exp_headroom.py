"""Quantum vs classical on a task where logistic regression on parity features is mis-specified: XOR arbiter PUFs, k = 2 or 3, n = 8 (review R2-4).
Every model gets the same tuning protocol: a small grid on 3 pilot PUFs (m = 80, disjoint seeds), then 10 fresh PUFs at m in {40, 80, 120}.
usage: python exp_headroom.py <k> [n_pufs]"""
import sys, json, time, itertools, numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from exp_quantum import make_vqc, train_vqc, vqc_predict, iqp_states, qkernel, feats
from puflib import *
import warnings; warnings.filterwarnings("ignore")
N = 8; MS = (40, 80, 120)
K = int(sys.argv[1]); NP = int(sys.argv[2]) if len(sys.argv) > 2 else 10
GRID = {"LR": [dict(C=c) for c in (1e3, 1.0, 0.1)],
        "SVM-RBF": [dict(C=c, gamma=g) for c in (1, 10, 100) for g in ("scale", 0.01, 0.1, 1.0)],
        "MLP": [dict(h=h, a=a) for h in ((32,), (64, 64)) for a in (1e-4, 1e-2)],
        "Q-kernel SVM": [dict(g=g) for g in (0.02, 0.05, 0.1, 0.25, 0.5)],
        "VQC": [dict(alpha=a) for a in (0.2, 0.4, 0.8)]}
VQC_STEPS, VQC_L = 400, 3
_circ = {}
def fit_eval(model, hp, C, y, Ct, yt, seed):
    X, Xt = feats(C), feats(Ct); Xb = np.hstack([X, np.ones((len(X), 1))]); Xtb = np.hstack([Xt, np.ones((len(Xt), 1))])
    if model == "LR": return float((LogisticRegression(C=hp["C"], max_iter=2000, fit_intercept=False).fit(Xb, y).predict(Xtb) == yt).mean())
    if model == "SVM-RBF": return float((SVC(kernel="rbf", C=hp["C"], gamma=hp["gamma"]).fit(X, y).predict(Xt) == yt).mean())
    if model == "MLP": return float((MLPClassifier(hp["h"], activation="tanh", alpha=hp["a"], max_iter=2000, random_state=seed).fit(X, y).predict(Xt) == yt).mean())
    if model == "Q-kernel SVM":
        Q, Qt = iqp_states(X, hp["g"]), iqp_states(Xt, hp["g"])
        return float((SVC(kernel="precomputed", C=10).fit(qkernel(Q, Q), y).predict(qkernel(Qt, Q)) == yt).mean())
    if model == "VQC":
        if hp["alpha"] not in _circ: _circ[hp["alpha"]] = make_vqc(N, VQC_L, hp["alpha"])
        circ = _circ[hp["alpha"]]; w, sb = train_vqc(circ, X, y.astype(float), N, VQC_L, VQC_STEPS, 0.08, seed)
        return float((vqc_predict(circ, w, sb, Xt) == yt).mean())

def data(seed, m):
    rng = np.random.default_rng(seed); puf = XORArbiterPUF(N, K, rng)
    return split_crps(puf, m, 2000, rng)

if __name__ == "__main__":
    t0 = time.time(); out = {"k": K, "n": N, "ms": MS, "pilot": {}, "chosen": {}, "acc": {}}
    for model, grid in GRID.items():                                  # --- tuning on pilot PUFs (identical protocol for every model)
        sc = []
        for hp in grid:
            a = [fit_eval(model, hp, *data(95000 + 10 * K + i, 80), seed=95000 + i) for i in range(3)]
            sc.append(float(np.mean(a)))
        best = int(np.argmax(sc)); out["pilot"][model] = {"grid": [str(h) for h in grid], "mean_acc": sc}; out["chosen"][model] = grid[best]
        print(K, model, "chosen", grid[best], round(max(sc), 3), round(time.time() - t0), flush=True)
    for model in GRID: out["acc"][model] = {str(m): [] for m in MS}
    for i in range(NP):                                                # --- evaluation on fresh PUFs
        for m in MS:
            d = data(520000 + 1000 * K + i, m)
            for model in GRID: out["acc"][model][str(m)].append(fit_eval(model, out["chosen"][model], *d, seed=520000 + i))
        print(K, "puf", i, {mo: round(float(np.mean(out["acc"][mo]["80"])), 3) for mo in GRID}, round(time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(OUT, f"headroom_k{K}_n{N}.json"), "w"), default=str)
