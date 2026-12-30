---
title: Experimental Settings, Seeds, Preprocessing and Hyperparameters
---

## Data
- File: wustl-ehms-2020_with_attacks_categories.csv, official WUSTL EHMS page, downloaded 24 December 2026.
- 16,318 records: 14,272 normal, 1,124 Spoofing, 922 Data Alteration. No missing values or duplicates.

## Preprocessing
1. Strip spaces from Dir and Flgs.
2. Remove SrcAddr, DstAddr, Sport, Dport, SrcMac, DstMac, Packet_num and Attack Category from inputs.
3. Remove constant columns: Dir, SrcGap, DstGap, DIntPktAct, dMinPktSz, Trans.
4. Remove duplicates (none found). Zero sensor readings are kept.
5. Inside the pipeline: one-hot encode Flgs, standardise numbers, create consistency features, apply SMOTE, classify.

## Seeds and splits
- Models, SMOTE, regressors and the 3-fold residual split: 42.
- Test 1: RepeatedStratifiedKFold, 5 splits, 5 repeats, seed 42 (results/folds.json).
- Test 2: stratified hold-out 80:20 and 70:30, seeds 1 to 30.

## Hyperparameters
| Component | Setting |
|---|---|
| Regressors | HistGradientBoostingRegressor, max_iter 200, learning_rate 0.1, max_depth 6, early_stopping False |
| SMOTE | k_neighbors 5 |
| XGBoost | n_estimators 300, max_depth 6, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8, logloss, n_jobs 1 |
| Random Forest | n_estimators 300, max_depth None, min_samples_leaf 1, n_jobs 1 |
| SVM | RBF, C 1.0, gamma scale, probability True |
| Logistic Regression | C 1.0, max_iter 2000, lbfgs |
| Dummy | most_frequent |
| Threshold | 0.5 |

No hyperparameter search was run. Library versions are in requirements.txt and results/environment.json.

## Added check (after the main results)
- Matched residuals: every residual comes from one of the three fold regressors (assignment seed 42); S3 and S4, four classifiers, same 25 folds. Holm correction across the 32 tests of the check.

## Choices made where the guide did not specify
- Early stopping is off in the regressors, so each runs the stated 200 iterations.
- The 3-fold split for out-of-fold residuals is shuffled.
- Holm correction covers all 12 tests (MCC and attack F1) together.
- Local explanations show the median-probability correct detection of each attack type.
- In the leakage demonstration, service names in Sport are replaced by port numbers; Packet_num is not used.
- Timing and experiments ran on a cloud Linux machine (2 processors, 7.8 GB RAM).
