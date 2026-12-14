#!/bin/sh
# Regenerates the round-2 tables from ../results (no simulation). Usage: PUF_OUT=../results sh analyze_round2.sh
for s in analyze_scaling_law_fit analyze_scaling_vs_breaks analyze_closedloop analyze_sensitivity analyze_xorattack analyze_headroom analyze_confirm_n8 analyze_confirm_n10 analyze_ablation analyze_xor_bayes_tables; do
  echo "=== $s"; python3 $s.py
done
python3 analyze_tanh_vs_qkernel.py ../results >> ../results/tables_round2.txt
python3 mkfigs_tables.py ../results ../figs_tables
