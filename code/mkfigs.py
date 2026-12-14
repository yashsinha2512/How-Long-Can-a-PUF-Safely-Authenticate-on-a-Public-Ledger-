import matplotlib, matplotlib.ticker
"""Figures for the LaTeX/PDF version, regenerated from the stored results. Usage: python mkfigs.py"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom
R = os.environ.get("PUF_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
FIG = os.path.join(R, "..", "figs"); os.makedirs(FIG, exist_ok=True)
J = lambda f: json.load(open(os.path.join(R, f)))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
def style(ax, xl, yl):
    ax.set_xscale("log"); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=.25)
# Fig 1
L = J("classical_lr.json"); fig, ax = plt.subplots(figsize=(6, 3.6))
for n, c in zip([16, 32, 64, 128], ["#9aa5b1", "#7b8794", "#1f6feb", "#52606d"]):
    d = L[f"lr_n{n}_k1"]; ms = sorted(int(k) for k in d)
    ax.plot(ms, [np.mean(d[str(m)]) for m in ms], "o-", ms=3, color=c, lw=2 if n == 64 else 1.3, label=f"n = {n}")
ax.axhline(.95, ls="--", color="grey", lw=1); ax.text(10.5, .953, "95% accuracy", fontsize=8, color="grey")
style(ax, "Training CRPs (log scale)", "Test accuracy"); ax.set_ylim(.5, 1.0); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_lr_learning_curves.png"), dpi=200); plt.close(fig)
# Fig 2 (quantum vs classical; panels for each n present)
panels = []
for n in [8, 10]:
    parts = [f for f in os.listdir(R) if f.startswith(f"quantum_n{n}_seed")]
    if not parts: continue
    o = None
    for f in sorted(parts):
        p = J(f)
        if o is None: o = p
        else:
            for k in o:
                for m in o[k]: o[k][m] = o[k][m] + p[k][m]
    panels.append((n, o))
fig, axs = plt.subplots(1, len(panels), figsize=(6.4 if len(panels) == 1 else 7.6, 3.4), squeeze=False)
for ax, (n, o) in zip(axs[0], panels):
    ms = sorted(int(m) for m in o["LR"]); N = len(o["LR"][str(ms[0])])
    sty = {"LR": ("#52606d", "-"), "MLP": ("#9aa5b1", "-"), "SVM-RBF": ("#c3ccd5", "-"), "Q-kernel SVM": ("#1f6feb", "-"), "VQC": ("#1f6feb", "--")}
    for k, (c, ls) in sty.items():
        mean = [np.mean(o[k][str(m)]) for m in ms]
        ax.plot(ms, mean, "o" + ls, ms=3, color=c, lw=2 if k == "LR" else 1.3, label=("MLP-32" if k == "MLP" else k))
    ax.axhline(.95, ls=":", color="grey", lw=1)
    style(ax, "Training CRPs (log scale)", "Test accuracy"); ax.set_ylim(.5, 1.0); ax.set_title(f"n = {n} ({N} PUFs)", fontsize=9)
    ax.set_xscale("log"); ax.set_xticks(ms); ax.set_xticklabels([str(m) for m in ms]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axs[0][0].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_quantum_vs_classical.png"), dpi=200); plt.close(fig)
# Fig 3
D = J("lifecycle.json"); S = D["sessions"]; fig, ax = plt.subplots(figsize=(6, 3.6))
for n, c in zip([16, 32, 64, 128], ["#9aa5b1", "#7b8794", "#1f6feb", "#52606d"]):
    E = np.array(D["err"][f"n{n}_b64"]); P = binom.cdf(9, 64, E).mean(0)
    ax.plot(S, P, "o-", ms=3, color=c, lw=2 if n == 64 else 1.3, label=f"n = {n}")
ax.axhline(.5, ls="--", color="grey", lw=1); ax.text(1.05, .52, "impersonation succeeds half the time", fontsize=8, color="grey")
style(ax, "Sessions revealed on the ledger (log scale)", "Impersonation probability"); ax.set_ylim(0, 1.0); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_impersonation_vs_sessions.png"), dpi=200); plt.close(fig)
print("figures written to", FIG)
