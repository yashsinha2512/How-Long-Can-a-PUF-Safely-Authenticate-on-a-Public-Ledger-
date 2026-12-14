"""Regenerates every table of the paper from the JSON files in RESULTS (default ../results). Usage: python analyze_all.py"""
import json, os, numpy as np
from scipy import stats
from scipy.stats import binom
R = os.environ.get("PUF_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
J = lambda f: json.load(open(os.path.join(R, f)))
rng = np.random.default_rng(12345); NB = 2000
def ci(x): x=np.asarray(x,float); return x.mean(), stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
def m_at(ms, mean, t):
    lm=np.log(np.asarray(ms,float))
    if mean[0]>=t: return float(ms[0])
    for i in range(1,len(ms)):
        if mean[i]>=t>mean[i-1]:
            f=(t-mean[i-1])/(mean[i]-mean[i-1]); return float(np.exp(lm[i-1]+f*(lm[i]-lm[i-1])))
    return float('nan')
def boot(fn, A):                      # A: instances x grid ; bootstrap over instances
    vals=[fn(A[rng.integers(0,len(A),len(A))]) for _ in range(NB)]
    v=np.array([x for x in vals if x==x]); return np.percentile(v,[2.5,97.5]) if len(v) else (np.nan,np.nan)
def behw(d,e,dl): return max(4/e*np.log2(2/dl), 8*d/e*np.log2(13/e))
out={}
print("## Table 1: LR, noise-free; CRPs for mean accuracy 90/95/99% (95% bootstrap CI for 95%)")
L=J("classical_lr.json")
for n in [16,32,64,128]:
    d=L[f"lr_n{n}_k1"]; ms=sorted(int(k) for k in d); A=np.array([d[str(m)] for m in ms]).T   # inst x m
    row=[m_at(ms,A.mean(0),t) for t in (.90,.95,.99)]
    lo,hi=boot(lambda B:m_at(ms,B.mean(0),.95),A)
    th=behw(n+1,.05,.05)
    print(f"n={n}: 90%={row[0]:.0f} 95%={row[1]:.0f} [{lo:.0f},{hi:.0f}] 99%={row[2]:.0f} | per stage={row[1]/n:.2f} | BEHW={th:.0f} ratio={th/row[1]:.0f}")
    out[f"t1_n{n}"]=dict(b90=row[0],b95=row[1],ci95=[lo,hi],b99=row[2],behw=th)
print("## noisy n=64")
for eta in [0.0,0.02,0.05,0.10]:
    key="lr_n64_k1" if eta==0 else f"lr_n64_k1_noise{eta}"
    d=L[key]; ms=sorted(int(k) for k in d); A=np.array([d[str(m)] for m in ms]).T
    lo,hi=boot(lambda B:m_at(ms,B.mean(0),.95),A)
    print(f"eta={eta}: 90%={m_at(ms,A.mean(0),.90):.0f} 95%={m_at(ms,A.mean(0),.95):.0f} [{lo:.0f},{hi:.0f}]")
print("## MLP on XOR PUFs, n=16 (mean±CI)")
M=J("classical_mlp.json")
for k in [2,3]:
    d=M[f"mlp_n16_k{k}"]; ms=sorted(int(x) for x in d); A=np.array([d[str(m)] for m in ms]).T
    print(k,{m:"%.3f±%.3f"%ci(A[:,i]) for i,m in enumerate(ms)}, "95%% budget=%.0f"%m_at(ms,A.mean(0),.95), "90%% budget=%.0f"%m_at(ms,A.mean(0),.90))
print("## Table 2: quantum vs classical (disjoint train/test)")
for n in [8,10]:
    parts=[f for f in os.listdir(R) if f.startswith(f"quantum_n{n}_seed")]
    if not parts: continue
    o=None
    for f in sorted(parts):
        p=J(f)
        if o is None: o=p
        else:
            for k in o:
                for m in o[k]: o[k][m]=o[k][m]+p[k][m]
    ms=sorted(int(m) for m in o["LR"]); N=len(o["LR"][str(ms[0])])
    print(f"n={n}, {N} PUFs, m={ms}")
    for k in o: print(f"  {k:13s}"," ".join("%.3f±%.3f"%ci(o[k][str(m)]) for m in ms))
    for k in ["SVM-RBF","MLP","Q-kernel SVM","VQC"]:
        ps=[]
        for m in ms:
            a=np.array(o[k][str(m)]); b=np.array(o["LR"][str(m)])
            ps.append(stats.wilcoxon(a,b).pvalue if np.any(a!=b) else 1.0)
        print(f"  Wilcoxon {k:13s}"," ".join("%.3f"%p for p in ps),"| mean diff vs LR:"," ".join("%+.3f"%(np.mean(o[k][str(m)])-np.mean(o["LR"][str(m)])) for m in ms))
    for k in o:
        A=np.array([o[k][str(m)] for m in ms]).T
        lo,hi=boot(lambda B:m_at(ms,B.mean(0),.90),A)
        print(f"  CRPs to 90%: {k:13s} {m_at(ms,A.mean(0),.90):.0f} [{lo:.0f},{hi:.0f}]  to 95%: {m_at(ms,A.mean(0),.95):.0f}")
print("## Table B1 tuning grid (n=8, m=80, seeds 90000-90002)")
T=J("tune_grid.json")
for k in ("vqc","qk"):
    for a,v in T[k].items(): print(" ",k,a,"%.3f"%np.mean(v))
if os.path.exists(os.path.join(R,"tune_grid_ext.json")):
    for a,v in J("tune_grid_ext.json").items(): print("  qk(ext)",a,"%.3f"%np.mean(v))
print("## Table B2 ablation")
if os.path.exists(os.path.join(R,"ablate_vqc.json")):
    A_=J("ablate_vqc.json")
    for k,v in A_.items(): print(" ",k,["%.3f"%x for x in v],"mean %.3f"%np.mean(v))
print("## Lifecycle")
D=J("lifecycle.json"); S=D["sessions"]
cell_keys=[k for k in D["err"] if k.startswith("n") and "_b" in k and "C0.1" not in k]
def curve(E,t): return binom.cdf(t,64 if False else 1,0)   # placeholder (unused)
def pcurve(E,b,t): return binom.cdf(t,b,E).mean(0)
def s50(E,b,t):
    P=pcurve(E,b,t); return next((s for s,p in zip(S,P) if p>=.5),float('nan'))
def s05(E,b,t):
    P=pcurve(E,b,t); ok=[s for s,p in zip(S,P) if p<=.05]; return max(ok) if ok else 0
print("theta n b | s50 [CI] | max s with P<=5% | theorem3 sessions | CRPs at s50")
for theta in [0.10,0.15,0.25]:
    for n in [16,32,64,128]:
        for b in [32,64,128]:
            E=np.array(D["err"][f"n{n}_b{b}"]); t=int(np.floor(theta*b)); e=t/b
            lo,hi=boot(lambda B:s50(B,b,t),E)
            t3=np.ceil(behw(n+1,e,.05)/b) if np.ceil(b*e)<=t else float('nan')
            print(f"{theta:.2f} {n:3d} {b:3d} | {s50(E,b,t)} [{lo:.0f},{hi:.0f}] | {s05(E,b,t)} | {t3:.0f} | {s50(E,b,t)*b}")
print("## Central setting b=64, theta=0.15 (t=9): P_imp by sessions; per-device spread")
b,t=64,9
for n in [16,32,64,128]:
    E=np.array(D["err"][f"n{n}_b{b}"]); Pd=binom.cdf(t,b,E)   # device x session
    print(f"n={n}:")
    for s in [1,2,3,5,6,8,12,16,24,40]:
        if s in S:
            j=S.index(s); print(f"   s={s:2d} mean={Pd[:,j].mean():.3f} median={np.median(Pd[:,j]):.3f} p10={np.percentile(Pd[:,j],10):.3f} p90={np.percentile(Pd[:,j],90):.3f}  frac(P>=0.5)={np.mean(Pd[:,j]>=.5):.2f}")
if "n64_b64_C0.1" in D["err"]:
    E=np.array(D["err"]["n64_b64_C0.1"]); P=pcurve(E,64,9); E0=np.array(D["err"]["n64_b64"]); P0=pcurve(E0,64,9)
    print("## strong-regularisation attacker (C=0.1), n=64: s50",s50(E,64,9)," vs C=1e3:",s50(E0,64,9)); print("   P_imp at s=1..8:",[ (s,round(P[S.index(s)],3),round(P0[S.index(s)],3)) for s in (1,2,3,4,5,6,8)])
print("genuine accept (eta=.05) for table B4:")
for theta in [0.10,0.15,0.25]: print(theta,[ "%.4f (%d)"%(binom.cdf(int(np.floor(theta*b)),b,.05),int(np.floor(theta*b))) for b in (32,64,128)])
print("random guess accept b=64 t=9: %.2e"%binom.cdf(9,64,.5))
print("## Table 4: noise-free control (theta=.15,b=64)")
if os.path.exists(os.path.join(R,"lifecycle_noiseless.json")):
    N=J("lifecycle_noiseless.json")
    for n in [16,32,64,128]:
        E0=np.array(N["err"][f"n{n}_b64"]); E1=np.array(D["err"][f"n{n}_b64"])
        P0=pcurve(E0,64,9); P1=pcurve(E1,64,9)
        e=9/64; t3=np.ceil(behw(n+1,e,.05)/64)
        print(f"n={n}: noisy s50={s50(E1,64,9)} P(s=1)={P1[0]:.3f} | noiseless s50={s50(E0,64,9)} P(s=1)={P0[0]:.3f} P(s=2)={P0[1]:.3f} | thm3={t3:.0f}")
