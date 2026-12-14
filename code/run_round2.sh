#!/bin/sh
# Round-2 experiments (closed-loop test, sensitivity, Bayes limit, XOR attacker, headroom, confirmatory test, ablation at alpha = 0.2).
# Usage: sh run_round2.sh   (from this directory; results go to ../results). Several hours on two CPU cores.
set -e
export PUF_OUT=../results PYTHONPATH=.
python3 ablate_vqc.py 0.2 10
for a in "1 64 64 0.15" "2 64 32 0.15" "3 64 128 0.15" "4 128 64 0.15" "5 128 128 0.15" "6 64 64 0.10" "7 128 32 0.15"; do python3 exp_closedloop.py $a 40; done
python3 exp_sensitivity.py 40
python3 exp_headroom.py 2 10
python3 exp_headroom.py 3 10
for a in "8 80" "8 120" "10 160" "10 320"; do python3 exp_bayes.py $a 10 530000; done
python3 exp_xorattack.py 32 2 6 4 800 500,1000,2000,4000
python3 exp_xorattack.py 32 3 6 4 800 2000,4000,8000,16000
python3 exp_xorattack.py 32 4 4 4 800 4000,8000,16000,32000,64000
python3 exp_xorattack.py 64 2 4 4 800 1000,2000,4000,8000
python3 exp_xorattack.py 64 3 4 4 800 4000,8000,16000,32000
python3 exp_confirm.py 8 30 950000 20,40,60
python3 exp_confirm.py 10 20 960000 40,80
python3 exp_confirm_tanh.py 8 30 950000 20,40,60   # post hoc structure-aware comparator (added after adversarial re-check)
sh analyze_round2.sh > ../results/tables_round2.txt
