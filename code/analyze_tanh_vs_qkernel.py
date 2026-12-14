"""Paired bootstrap of product-of-tanh attacker minus quantum kernel on the n = 8, k = 2 confirmatory PUFs (seed 2, 4000 resamples),
and Wilson intervals for the closed-loop unsafe counts. usage: python analyze_tanh_vs_qkernel.py <results dir>"""
import sys, json, os, numpy as np
from math import sqrt
R = sys.argv[1] if len(sys.argv) > 1 else "../results"
t = json.load(open(os.path.join(R, "confirm_k2_n8_tanh.json"))); c = json.load(open(os.path.join(R, "confirm_k2_n8.json")))
rng = np.random.default_rng(2)
for m in ["20", "40", "60"]:
    a = np.array(t["acc"][m]); q = np.array(c["acc"]["Q-kernel SVM"][m]); d = a - q
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    print(m, "tanh %.3f Qk %.3f diff %.3f [%.3f, %.3f]" % (a.mean(), q.mean(), d.mean(), *np.percentile(bs, [2.5, 97.5])))
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; ce = (p + z * z / (2 * n)) / den; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den; return ce - h, ce + h
print("Wilson 1/280", wilson(1, 280), "1/40", wilson(1, 40))
