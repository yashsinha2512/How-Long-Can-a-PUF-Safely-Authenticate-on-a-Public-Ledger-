import sys, json, time, itertools, numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from puflib import *
import warnings; warnings.filterwarnings("ignore")

# ---------- quantum kernel (IQP-style feature map, exact statevector, numpy) ----------
def walsh(n):
    H = np.array([[1,1],[1,-1]])/np.sqrt(2); M = np.array([[1.]])
    for _ in range(n): M = np.kron(M, H)
    return M
def zbits(n):  # z in {+1,-1}^n for each basis index, shape (2^n, n)
    idx = np.arange(2**n)
    return 1 - 2*((idx[:,None] >> (n-1-np.arange(n))) & 1)
def iqp_states(X, gamma, reps=2):
    m, n = X.shape; Z = zbits(n); H = walsh(n)
    pairs = list(itertools.combinations(range(n), 2))
    ZZ = np.stack([Z[:,i]*Z[:,j] for i,j in pairs], 1)         # (2^n, P)
    XX = np.stack([X[:,i]*X[:,j] for i,j in pairs], 1)         # (m, P)
    phase = gamma*(X @ Z.T) + gamma*(XX @ ZZ.T)                 # (m, 2^n)
    D = np.exp(1j*phase)
    psi = np.tile(H[:,0], (m,1)).astype(complex)                # H^n |0>
    for r in range(reps):
        psi = psi * D
        if r < reps-1: psi = psi @ H.T
        # final H after last diagonal, standard form U_phi H^n repeated; add last H
    psi = psi @ H.T
    return psi
def qkernel(A, B): return np.abs(A.conj() @ B.T)**2

# ---------- variational quantum classifier (PennyLane statevector, autograd) ----------
def make_vqc(n, L, alpha):
    dev = qml.device("default.qubit", wires=n)
    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circ(x, w):
        for i in range(n): qml.RY(alpha*x[..., i], wires=i)
        for l in range(L):
            for i in range(n):
                qml.RY(w[l,i,0], wires=i); qml.RZ(w[l,i,1], wires=i)
            for i in range(n): qml.CNOT(wires=[i, (i+1)%n])
        return qml.expval(qml.PauliZ(0))
    return circ
def train_vqc(circ, X, y, n, L, steps, lr, seed):
    rng = np.random.default_rng(seed)
    w = pnp.array(rng.normal(0, 0.3, size=(L,n,2)), requires_grad=True)
    sb = pnp.array([3.0, 0.0], requires_grad=True)
    Xp = pnp.array(X, requires_grad=False); yp = pnp.array(y, requires_grad=False)
    opt = qml.AdamOptimizer(lr)
    def cost(w, sb):
        f = circ(Xp, w); z = yp*(sb[0]*f + sb[1])
        return pnp.mean(pnp.log(1+pnp.exp(-z)))
    for _ in range(steps):
        (w, sb) = opt.step(cost, w, sb)
    return w, sb
def vqc_predict(circ, w, sb, X):
    f = np.concatenate([np.asarray(circ(pnp.array(X[i:i+1000]), w)) for i in range(0, len(X), 1000)])
    return np.sign(sb[0]*f + sb[1])

def feats(C): return parity_features(C).astype(float)

def run(n, ms, n_inst, seed0, L=3, alpha=0.4, gamma=0.25, steps=120, lr=0.08, ntest=2000, do_vqc=True, tag=""):
    """Train/test challenges are disjoint and drawn without replacement (split_crps)."""
    circ = make_vqc(n, L, alpha)
    out = {k:{m:[] for m in ms} for k in ["LR","SVM-RBF","MLP","Q-kernel SVM","VQC"]}
    for s in range(n_inst):
        rng = np.random.default_rng(seed0+s)
        puf = XORArbiterPUF(n,1,rng)
        for m in ms:
            C, y, Ct, yt = split_crps(puf, m, ntest, rng); X = feats(C); Xt = feats(Ct)
            Xb = np.hstack([X, np.ones((m,1))]); Xtb = np.hstack([Xt, np.ones((len(Xt),1))])
            if len(set(y)) < 2:
                for k in out: out[k][m].append(0.5)
                continue
            out["LR"][m].append(float((LogisticRegression(C=1e3,max_iter=2000,fit_intercept=False).fit(Xb,y).predict(Xtb)==yt).mean()))
            out["SVM-RBF"][m].append(float((SVC(kernel="rbf",C=10,gamma="scale").fit(X,y).predict(Xt)==yt).mean()))
            out["MLP"][m].append(float((MLPClassifier((32,),activation="tanh",max_iter=500,random_state=seed0+s).fit(X,y).predict(Xt)==yt).mean()))
            Q = iqp_states(X, gamma); Qt = iqp_states(Xt, gamma)
            svc = SVC(kernel="precomputed", C=10).fit(qkernel(Q,Q), y)
            out["Q-kernel SVM"][m].append(float((svc.predict(qkernel(Qt,Q))==yt).mean()))
            if do_vqc:
                w, sb = train_vqc(circ, X, y.astype(float), n, L, steps, lr, seed=seed0+s)
                out["VQC"][m].append(float((vqc_predict(circ, w, sb, Xt)==yt).mean()))
        print(tag, "inst", s, {k:{m:round(v[m][-1],2) for m in ms if v[m]} for k,v in out.items() if k in ("LR","Q-kernel SVM","VQC")}, flush=True)
    return out

if __name__ == "__main__":
    # usage: python exp_quantum.py <n> <seed0> <n_inst> <alpha> <gamma>
    n=int(sys.argv[1]); seed0=int(sys.argv[2]); k=int(sys.argv[3]); alpha=float(sys.argv[4]); gamma=float(sys.argv[5])
    ms = {8:[10,20,40,80,120], 10:[20,40,80,160,320]}[n]
    o = run(n, ms, k, seed0, alpha=alpha, gamma=gamma, tag=f"n{n}p{seed0}")
    json.dump(o, open(os.path.join(OUT, f"quantum_n{n}_seed{seed0}.json"),"w"))
