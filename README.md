# Reproducibility package

**Paper:** *How Long Can a PUF Safely Authenticate on a Public Ledger?* (Y. Sinha and A. Singh), with its Supplementary Material.
**Contents:** the simulator, every experiment script, every analysis script, all raw result files and the regenerated tables and figures.

## There is no external dataset
All data are produced by the simulator in `code/puflib.py` (additive-delay arbiter and XOR arbiter PUFs with Gaussian stage delays, uniform random challenges, optional label noise). The "datasets" are the raw simulator outputs in `results/`; `DATA_DICTIONARY.md` describes each file. Rerunning the experiments regenerates them from the seeds below, but the stored files are the ones every number in the paper was computed from.

## Quick start (about 2 minutes, no simulation)
```
pip install -r requirements.txt
sh run_everything.sh analyze      # regenerates every table and figure from results/ and runs check_reproduction.py
```
`check_reproduction.py` should print five PASS lines (580 CRPs for 95% accuracy at n = 64; Theorem 3 guarantee of 378 sessions; c = 0.4395; interpolated break 2.67 sessions at n = 64; hindsight-calibrated limit 2.29 sessions at a 5% target).

## Full rerun
```
sh run_everything.sh              # run_all.sh (round 1, about 1.5-2 h) + run_round2.sh (several hours) on two CPU cores
```
Single experiments: `cd code; PUF_OUT=../results PYTHONPATH=. python3 exp_<name>.py <args>`; the arguments are in `run_all.sh` and `run_round2.sh`. Rerunning overwrites `results/`; copy it first if you want to compare. Bootstrap intervals use fixed seeds but depend on resampling order, so endpoints can differ in the third decimal between scripts that print the same row.

Environment used: Python 3.13, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2, PennyLane 0.45.1 (`default.qubit`, back-propagated gradients); two CPU cores, no GPU. Quantum-kernel Gram matrices use an exact NumPy state-vector routine inside the scripts. PennyLane is needed only for the quantum experiments.

## Layout
| Path | What it holds |
|---|---|
| `code/puflib.py` | PUF simulator, parity features, disjoint train/test sampling |
| `code/exp_*.py`, `tune_grid*.py`, `ablate_vqc.py` | experiments (write JSON to `$PUF_OUT`, default `../results`) |
| `code/analyze_*.py`, `analyze_round2.sh` | analysis: one script per table family |
| `code/mkfigs.py`, `mkfigs_tables.py` | figures from stored results |
| `code/analyze_review_fixes.py` | post-review re-analyses: bootstrap of c, interpolated break points, effective c, extra closed-loop baselines |
| `code/check_reproduction.py` | headline-number check |
| `code/run_all.sh`, `run_round2.sh` | experiment pipelines; `run_everything.sh` runs both |
| `results/*.json, *.csv, *.log` | raw simulator outputs (4.6 MB in total) |
| `results/tables_round1.txt`, `tables_round2.txt`, `review_fixes_output.txt` | regenerated tables (script headings use the earlier numbering; see the map below) |
| `results/closedloop_v1_bugged/` | a discarded first closed-loop run whose monitor used an upper instead of a lower confidence bound; kept for transparency, not cited |
| `results/analysis_notebook.ipynb`, `experiment_log.md` | the notebook and log of the analysis session in which the paper's numbers were produced |
| `figures/` | the paper's figure files; `fig_flow.png` is drawn by `flow.py`; `js_sources/` holds the chart-drawing scripts for the learning-curve, quantum and impersonation figures |

## Map from the paper to scripts and files
| Paper item | Script | Raw files |
|---|---|---|
| Table 3, Figures 2-3 (classical budgets, learning curves, budget vs Theorem 1) | `analyze_all.py` (its "Table 1"), `mkfigs.py`, `mkfigs_tables.py` | `classical_lr.json`, `classical_mlp.json` |
| Equation (9), c = 0.439 and its interval; effective c | `analyze_scaling_law_fit.py`, `analyze_review_fixes.py` | `classical_lr.json` |
| Table 4, Figure 4 (quantum vs classical, n = 8, 10) | `analyze_all.py` (its "Table 2"), `mkfigs.py` | `quantum_n8_seed500000.json`, `quantum_n10_seed51000{0,3}.json` |
| Table 5, Figure 6 (lifecycle, break points) | `analyze_all.py`, `analyze_scaling_vs_breaks.py`, `analyze_review_fixes.py` | `lifecycle.json`, `lifecycle_noiseless.json` |
| Table 6 and closed-loop text (policies, baselines) | `analyze_closedloop.py`, `analyze_review_fixes.py` | `closedloop_n*_t*.json`, `closedloop_policy_table.csv` |
| Figure 5, Table S8 (confirmatory test, n = 8 and 10; post hoc tanh attacker) | `analyze_confirm_n8.py`, `analyze_confirm_n10.py`, `analyze_tanh_vs_qkernel.py`, `mkfigs_tables.py` | `confirm_k2_n8.json`, `confirm_k2_n10.json`, `confirm_k2_n8_tanh.json` |
| Table S1 (tuning grid) | `analyze_all.py` ("Table B1") | `tune_grid.json`, `tune_grid_ext.json` |
| Table S2 (ablation) | `analyze_ablation.py` | `ablate_vqc*.json` |
| Tables S3-S4 (full lifecycle grid, acceptance probabilities) | `analyze_all.py` | `lifecycle.json` |
| Table S5 (structure-aware XOR attacker) | `analyze_xorattack.py` | `xorattack_n*_k*.json` |
| Table S6 (Bayes limit) | `analyze_xor_bayes_tables.py` | `bayes_n*_m*.json` |
| Table S7 (XOR headroom, discovery sample) | `analyze_headroom.py` | `headroom_k2_n8.json`, `headroom_k3_n8.json` |
| Table S10 (Wilcoxon p-values for Table 4) | `analyze_all.py` | quantum result files |
| Table S11, Figure S2 (sensitivity) | `analyze_sensitivity.py` | `sensitivity.json` |
| Figures S1, S3 | `mkfigs_tables.py` | numbers of Tables 5 and 6 |
| Table 1, Table S9 (related work) | none: a literature comparison written by the authors | |

Script output headings still carry the earlier numbering: "Table 1" = paper Table 3; "Table 2" = Table 4; "Table 3/4" = Table 5; "Table B1-B8" = Tables S1-S8.

## Seeds
PUF instance i of a run uses seed0 + i. Classical learning curves 100000 + 1000n; noisy labels 202000, 205000, 210000 (2%, 5%, 10%); XOR runs 302000, 303000 (k = 2, 3); quantum n = 8 500000; quantum n = 10 510000 and 510003; lifecycle 400000 + 1000c (cell c = 1 to 12); tuning 90000; ablation 61000; Bayes limit 530000; confirmatory 950000 (n = 8) and 960000 (n = 10); closed loop 700000 + 1000c; sensitivity 800000 + 1000j; XOR attacker 540000 + 1000k; headroom 95000 and 520000 + 1000K. Bootstrap seeds: 12345 in `analyze_all.py` and `analyze_review_fixes.py` (c), 7 for the break-point bootstrap, 2 elsewhere.

## Notes
- Train and test challenges are disjoint and drawn without replacement. An earlier round that drew challenges with replacement was discarded and is not included.
- Several `analyze_*.py` scripts were extracted from the analysis notebook cells that produced the paper's numbers (cell numbers are in each file's first line).
- `exp_confirm_tanh.py` is a post hoc comparator added after review; it is not part of the pre-registered test.
- Not included because they were not run: joint kernel tuning, longer VQC training, kernels at n = 12 to 20, finite-shot kernels (see the paper's limitations).
- No licence is set. Add one (for example MIT for code and CC BY 4.0 for data) before making the repository public, and add the repository DOI to the paper's Data and code availability statement.
