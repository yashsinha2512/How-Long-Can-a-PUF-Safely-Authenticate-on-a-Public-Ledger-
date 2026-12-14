import sys, json, time, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from puflib import *
import warnings; warnings.filterwarnings("ignore")

def feat(C):
    P = parity_features(C); return np.hstack([P, np.ones((len(C),1))])

def run_lr(n, ms, n_inst, seed0, ntest=20000, noise=0.0):
    res = {m: [] for m in ms}
    for s in range(n_inst):
        rng = np.random.default_rng(seed0 + s)
        puf = XORArbiterPUF(n, 1, rng)
        for m in ms:
            C, y, Ct, yt = split_crps(puf, m, ntest, rng, noise)   # disjoint train/test, clean test labels
            Xt = feat(Ct)
            clf = LogisticRegression(C=1e3, max_iter=2000, fit_intercept=False)
            if len(set(y)) < 2: res[m].append(0.5); continue
            clf.fit(feat(C), y)
            res[m].append(float((clf.predict(Xt) == yt).mean()))
    return res

def run_mlp(n, k, ms, n_inst, seed0, ntest=20000):
    res = {m: [] for m in ms}
    for s in range(n_inst):
        rng = np.random.default_rng(seed0 + s)
        puf = XORArbiterPUF(n, k, rng)
        for m in ms:
            C, y, Ct, yt = split_crps(puf, m, ntest, rng); Xt = parity_features(Ct)
            clf = MLPClassifier(hidden_layer_sizes=(64,64), activation='tanh', solver='adam',
                                learning_rate_init=3e-3, max_iter=400, early_stopping=False,
                                random_state=s, tol=1e-5, n_iter_no_change=30)
            clf.fit(parity_features(C), y)
            res[m].append(float((clf.predict(Xt) == yt).mean()))
    return res

if __name__ == "__main__":
    out = {}
    t0 = time.time()
    ms = [10,20,40,80,160,320,640,1280,2560,5120]
    for n in [16, 32, 64, 128]:
        out[f"lr_n{n}_k1"] = run_lr(n, ms, 20, 100000+1000*n)
        print("lr", n, {m: round(float(np.mean(v)),3) for m,v in out[f"lr_n{n}_k1"].items()}, round(time.time()-t0), flush=True)
    # noisy-CRP case (ledger observer sees noisy responses), n=64, 5% flip
    for eta in [0.02, 0.05, 0.10]:
        out[f"lr_n64_k1_noise{eta}"] = run_lr(64, ms, 20, 200000+1000*int(eta*100), noise=eta)
        print("lr noisy", eta, {m: round(float(np.mean(v)),3) for m,v in out[f"lr_n64_k1_noise{eta}"].items()}, round(time.time()-t0), flush=True)
    json.dump(out, open(os.path.join(OUT,"classical_lr.json"),"w"))
    # XOR PUF with MLP, n=16
    out2 = {}
    for k, ms2 in [(2,[500,1000,2000,5000,10000,20000]), (3,[2000,5000,10000,20000,50000])]:
        out2[f"mlp_n16_k{k}"] = run_mlp(16, k, ms2, 5, 300000+1000*k)
        print("mlp", k, {m: round(float(np.mean(v)),3) for m,v in out2[f"mlp_n16_k{k}"].items()}, round(time.time()-t0), flush=True)
        json.dump(out2, open(os.path.join(OUT,"classical_mlp.json"),"w"))
