"""Confirmatory test of the XOR k=2 small-data signal (review R2-4). Hyperparameters FROZEN from exp_headroom.py (k=2 pilot choices).
usage: python exp_confirm.py <n> <n_pufs> <seed0> m1,m2,..."""
import sys, json, numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from exp_quantum import iqp_states, qkernel, feats
from puflib import *
import warnings; warnings.filterwarnings("ignore")
n, NP, seed0 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); ms = [int(v) for v in sys.argv[4].split(",")]
K = 2; res = {"n": n, "k": K, "ms": ms, "acc": {}}
M = ["LR", "SVM-RBF", "MLP", "Poly2-SVM", "Q-kernel SVM"]
for mo in M: res["acc"][mo] = {str(m): [] for m in ms}
for i in range(NP):
    for m in ms:
        rng = np.random.default_rng(seed0 + i); puf = XORArbiterPUF(n, K, rng)
        C, y, Ct, yt = split_crps(puf, m, 2000, rng); X, Xt = feats(C), feats(Ct)
        Xb, Xtb = np.hstack([X, np.ones((m, 1))]), np.hstack([Xt, np.ones((len(Xt), 1))])
        res["acc"]["LR"][str(m)].append(float((LogisticRegression(C=1.0, max_iter=2000, fit_intercept=False).fit(Xb, y).predict(Xtb) == yt).mean()))
        res["acc"]["SVM-RBF"][str(m)].append(float((SVC(kernel="rbf", C=100, gamma=0.01).fit(X, y).predict(Xt) == yt).mean()))
        res["acc"]["MLP"][str(m)].append(float((MLPClassifier((64, 64), activation="tanh", alpha=1e-4, max_iter=2000, random_state=seed0 + i).fit(X, y).predict(Xt) == yt).mean()))
        res["acc"]["Poly2-SVM"][str(m)].append(float((SVC(kernel="poly", degree=2, C=10, gamma="scale", coef0=1).fit(X, y).predict(Xt) == yt).mean()))
        Q, Qt = iqp_states(X, 0.05), iqp_states(Xt, 0.05)
        res["acc"]["Q-kernel SVM"][str(m)].append(float((SVC(kernel="precomputed", C=10).fit(qkernel(Q, Q), y).predict(qkernel(Qt, Q)) == yt).mean()))
    print(n, i, {mo: round(res["acc"][mo][str(ms[0])][-1], 2) for mo in M}, flush=True)
json.dump(res, open(os.path.join(OUT, f"confirm_k2_n{n}.json"), "w"))
