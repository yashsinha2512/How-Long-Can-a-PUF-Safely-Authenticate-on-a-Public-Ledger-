#!/bin/sh
# Regenerates every result, table and figure of the paper (about 1.5 hours on two CPU cores).
# Usage: sh run_all.sh      (run from this directory; results go to ../results, figures to ../figs)
set -e
export PUF_OUT=../results
python3 exp_classical.py
python3 exp_lifecycle.py
python3 exp_lifecycle_noiseless.py
python3 tune_grid.py
python3 tune_grid_ext.py
python3 exp_quantum.py 8 500000 10 0.2 0.05
python3 exp_quantum.py 10 510000 3 0.2 0.05
python3 exp_quantum.py 10 510003 3 0.2 0.05
python3 ablate_vqc.py
python3 analyze_all.py > ../results/tables.txt
python3 mkfigs.py
