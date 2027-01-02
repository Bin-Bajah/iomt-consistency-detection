# Network-Biometric Consistency-Based Explainable Cyber-Attack Detection in the IoMT

Detects attacks in the WUSTL-EHMS-2020 dataset and tests whether "consistency" features
(how far each vital sign is from what the network behaviour predicts) improve detection.

## Install (Windows, PowerShell, Python 3.13)

    py -3.13 -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt

Download `wustl-ehms-2020_with_attacks_categories.csv` from
https://research.engineering.wustl.edu/~jain/ehms/index.html and put it in the `data` folder.

Version check (2 Jan 2027): a fresh install of requirements.txt gave the same saved folds and reproduced the saved scores on 2 of the 25 folds (all four setups, all four classifiers).

## Run the application

    .\.venv\Scripts\python -m streamlit run app/app.py

## Reproduce the experiments (from the `src` folder)

| Order | Command | What it does |
|---|---|---|
| 1 | `python stage1_prepare.py` | cleaning, inspection, saved folds |
| 2 | `python test_consistency.py` then `python stage2_consistency.py` | leakage checks, R², residual plots |
| 3 | `python run_test1.py 0 1` then `python summarise_test1.py` | Test 1 (several hours) |
| 4 | `python stage4_shap.py 0 1`, set `$env:OMP_NUM_THREADS=1`, `python stage4_timing.py`, `python stage4_analyse.py` | SHAP and timing |
| 5 | `python stage5_stats.py`, `python stage5_leaky.py`, `python stage5_test2.py 0 1`, `python stage5_collect.py` | statistics, leakage demo, Test 2 |
| check | `python sensitivity_matched.py` | added check: XGBoost with all residuals computed alike |
| check | `python sensitivity_matched_all.py 0 1`, `python matched_stats.py`, `python investigate_s4.py` | matched check for all classifiers, S4 investigation |
| check | `python residual_gap.py` | train against test residuals (median and 95th percentile) |

Use the Python inside `.venv`. Finished runs are skipped, so an interrupted run can be restarted.

Results in `results/leaky_results.csv` are **LEAKY** and are not real performance figures.

Reference study: Gopinath et al. (2025), Research Square preprint, doi:10.21203/rs.3.rs-5737066/v1.
