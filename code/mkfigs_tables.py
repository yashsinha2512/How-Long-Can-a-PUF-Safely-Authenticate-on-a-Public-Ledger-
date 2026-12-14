"""Figures 2 and 5 to 8 of the paper, drawn from the numbers printed in Tables 1, 4, 5, 6 and B8 (and from the confirmatory result files for Figure 8).
usage: python mkfigs_tables.py <results dir> <output dir>   (Figure 8 intervals: percentile bootstrap, seed 2, 4000 resamples)"""
import sys, os, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
R = sys.argv[1] if len(sys.argv) > 1 else "../results"; O = sys.argv[2] if len(sys.argv) > 2 else "figs"; os.makedirs(O, exist_ok=True)
BLUE, GREY, LGREY, DARK = "#1f5fa8", "#8a8a8a", "#c9c9c9", "#333333"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
kfmt = lambda v, p: f"{v/1e6:g}M" if v >= 1e6 else f"{v/1e3:g}k" if v >= 1e3 else f"{v:g}"
n = np.array([16, 32, 64, 128])
def ratio_plot(fn, lo, hi, other, ylab, title, ylim, labs):
    fig, ax = plt.subplots(figsize=(6.0, 2.9)); ax.plot(n, hi, "s-", color=GREY, ms=5, lw=1.5)
    if other is not None: ax.plot(n, other, "o-", color=BLUE, ms=5, lw=1.4, mfc="white")
    ax.plot(n, lo, "o-", color=BLUE, ms=5, lw=1.8)
    for x, a, b in zip(n, lo, hi):
        ax.plot([x, x], [a * 1.25, b / 1.25], color=LGREY, lw=1, ls=(0, (3, 2)), zorder=0)
        ax.annotate(f"{b/a:.0f}×", (x, np.sqrt(a * b)), ha="center", va="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=1.2))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.xaxis.set_major_locator(FixedLocator(n)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{int(v)}")); ax.yaxis.set_major_formatter(FuncFormatter(kfmt)); ax.set_ylim(*ylim)
    ax.set_xlabel("Number of stages n"); ax.set_ylabel(ylab); ax.set_title(title, loc="left")
    for y, t, c in labs: ax.text(138, y, t, color=c, fontsize=8, va="center")
    fig.savefig(os.path.join(O, fn)); plt.close(fig)
ratio_plot("fig_budget_vs_ceiling.png", np.array([147, 287, 580, 1199]), np.array([21821, 42358, 83433, 165582]), None, "CRPs (log scale)",
           "Measured budgets lie about 140 times below the sufficient size", (60, 5e5), [(165582, "Theorem 1\nsufficient size", DARK), (1199, "logistic regression,\n95% accuracy", BLUE)])
ratio_plot("fig_break_vs_guarantee.png", np.array([1, 2, 3, 6]), np.array([99, 192, 378, 749]), np.array([2, 3, 6, 12]), "Sessions of 64 CRPs (log scale)",
           "The noise-free break comes 96 to 126 times earlier than guaranteed", (0.6, 2000), [(749, "Theorem 3\nguaranteed break", DARK), (15.6, "measured, 5% label noise", BLUE), (3.7, "measured, noise-free", BLUE)])
# Figure 6 (Table 5, rho = 5%)
pol = [("Oracle", 3.21, 0.0), ("EAL, one attacker", 3.02, 18.9), ("EAL, point estimate", 3.25, 18.6), ("Rule of thumb", 4.00, 61.4), ("Fixed 2", 2.00, 7.9), ("Fixed 4", 4.00, 63.9), ("Fixed 8", 8.0, 100.0), ("No retirement", 17.0, 100.0)]
off = {"Oracle": (8, -1, "left"), "EAL, one attacker": (8, 11, "center"), "EAL, point estimate": (10, -9, "left"), "Rule of thumb": (-8, -8, "right"), "Fixed 2": (-8, 5, "right"), "Fixed 4": (8, 4, "left"), "Fixed 8": (0, -14, "center"), "No retirement": (0, -14, "center")}
fig, ax = plt.subplots(figsize=(6.0, 3.3))
for nm, x, y in pol:
    ax.scatter(x, y, s=30, color=DARK if nm == "Oracle" else GREY, marker="D" if nm == "Oracle" else "o", zorder=3, edgecolor="white", lw=0.6)
    dx, dy, ha = off[nm]; ax.annotate(nm, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8, color=DARK)
ax.scatter(2.40, 0.4, s=50, color=BLUE, zorder=3, edgecolor="white", lw=0.6)
ax.annotate("EAL monitor, two attackers,\nlower bound (0.4% unsafe)", (2.40, 0.4), xytext=(1.45, 42), ha="left", va="center", fontsize=8, color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8, shrinkA=2, shrinkB=4))
ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator([2, 3, 4, 8, 16])); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{int(v)}"))
ax.set_xlim(1.3, 24); ax.set_ylim(-6, 112); ax.set_xlabel("Sessions served per device (log scale; mean)"); ax.set_ylabel("Devices given an unsafe session (%)")
ax.set_title("Only the two-attacker monitor serves most of the oracle's sessions and stays safe", loc="left"); fig.savefig(os.path.join(O, "fig_policy_tradeoff.png")); plt.close(fig)
# Figure 7 (Table 6)
var = ["Independent flips (default)", "No label noise", "Margin-dependent noise", "Correlated stage weights", "Response bias", "Noise, correlation, bias together"]
orc = [2.23, 1.80, 1.80, 2.30, 2.03, 1.73]; eal = [1.68, 1.40, 1.10, 1.73, 1.60, 1.05]
fig, ax = plt.subplots(figsize=(4.5, 2.9)); y = np.arange(6)[::-1]
for yi, o, e in zip(y, orc, eal):
    ax.plot([e, o], [yi, yi], color=LGREY, lw=2.5, zorder=1); ax.scatter(o, yi, color=GREY, s=34, zorder=3); ax.scatter(e, yi, color=BLUE, s=34, zorder=3)
    ax.text(o + 0.06, yi, f"{o:.2f}", va="center", fontsize=8, color=DARK); ax.text(e - 0.06, yi, f"{e:.2f}", va="center", ha="right", fontsize=8, color=BLUE)
ax.set_yticks(y); ax.set_yticklabels(var); ax.set_xlim(0.5, 2.75); ax.set_xlabel("Sessions served per device (ρ = 5%, 40 PUFs)")
ax.scatter([], [], color=GREY, s=34, label="Oracle"); ax.scatter([], [], color=BLUE, s=34, label="EAL monitor"); ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False)
ax.set_title("The monitor stays below the oracle in every variant", loc="left", pad=22); fig.savefig(os.path.join(O, "fig_sensitivity.png")); plt.close(fig)
# Figure 8 (Table B8 and the post hoc structure-aware attacker); quantum kernel minus comparator
c8 = json.load(open(os.path.join(R, "confirm_k2_n8.json"))); c10 = json.load(open(os.path.join(R, "confirm_k2_n10.json"))); t8 = json.load(open(os.path.join(R, "confirm_k2_n8_tanh.json")))
def ci(d):
    d = np.array(d); r = np.random.default_rng(2); bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(4000)]; return d.mean(), *np.percentile(bs, [2.5, 97.5])
rows = [("n = 8 (confirmatory, 40 CRPs)", None)] + [(f"  vs {l}", ci(np.array(c8["acc"]["Q-kernel SVM"]["40"]) - np.array(c8["acc"][k]["40"]))) for k, l in [("SVM-RBF", "RBF SVM (primary)"), ("MLP", "MLP"), ("Poly2-SVM", "degree-2 polynomial SVM")]]
rows += [("n = 10 (exploratory, 40 CRPs)", None)] + [(f"  vs {l}", ci(np.array(c10["acc"]["Q-kernel SVM"]["40"]) - np.array(c10["acc"][k]["40"]))) for k, l in [("SVM-RBF", "RBF SVM"), ("MLP", "MLP"), ("Poly2-SVM", "degree-2 polynomial SVM")]]
rows += [("n = 8, structure-aware attacker (post hoc)", None)] + [(f"  at {m} CRPs", ci(np.array(c8["acc"]["Q-kernel SVM"][m]) - np.array(t8["acc"][m]))) for m in ["20", "40", "60"]]
fig, ax = plt.subplots(figsize=(6.0, 3.8)); yy = np.arange(len(rows))[::-1]
for yi, (lab, v) in zip(yy, rows):
    if v is None: ax.text(-0.295, yi, lab, fontsize=8.5, fontweight="bold", va="center", color=DARK)
    else:
        col = BLUE if "primary" in lab else GREY; ax.plot([v[1], v[2]], [yi, yi], color=col, lw=1.8); ax.scatter(v[0], yi, color=col, s=28, zorder=3); ax.text(-0.285, yi, lab.strip(), fontsize=8, va="center", color=DARK)
ax.axvline(0, color=DARK, lw=0.8); ax.set_yticks([]); ax.set_xlim(-0.30, 0.09); ax.set_ylim(-0.7, 11.7); ax.set_xticks([-0.15, -0.10, -0.05, 0, 0.05]); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_bounds(-0.16, 0.09)
ax.set_xlabel("Quantum-kernel accuracy minus comparator accuracy (95% bootstrap interval)", x=0.65); ax.set_title("The kernel's edges are small and not consistent across sizes or comparators", loc="left", pad=10)
fig.savefig(os.path.join(O, "fig_confirmatory_forest.png")); plt.close(fig)
