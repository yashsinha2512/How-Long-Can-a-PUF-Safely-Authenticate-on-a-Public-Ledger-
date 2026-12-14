"""Quick check that the stored results reproduce the paper's headline numbers (no simulation, about 1 minute).
Usage: cd code; python3 check_reproduction.py"""
import json, os, re, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(here, '..', 'results')
out = subprocess.run([sys.executable, os.path.join(here, 'analyze_all.py')], capture_output=True, text=True, env={**os.environ, 'PUF_OUT': R}).stdout
fix = subprocess.run([sys.executable, os.path.join(here, 'analyze_review_fixes.py')], capture_output=True, text=True, env={**os.environ, 'PUF_OUT': R}).stdout
checks = [
 ('CRPs for 95% accuracy at n=64 (noise-free)', out, r'n=64: 90%=277 95%=580'),
 ('Theorem 3 guarantee at b=64, theta=0.15 (sessions)', out, r'thm3=378'),
 ('Error-law constant c', fix, r'c 0\.4395'),
 ('Interpolated break at n=64 (sessions)', fix, r'n 64 interp 2\.67'),
 ('Hindsight-calibrated fixed limit, rho=5%', fix, r'hindsight-calibrated K served 2\.29'),
]
bad = 0
for name, text, pat in checks:
    ok = re.search(pat, text) is not None; bad += not ok
    print(('PASS ' if ok else 'FAIL ') + name)
sys.exit(1 if bad else 0)
