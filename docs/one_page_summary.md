---
title: Implementation and Findings Summary
---

**Aim.** Test whether network–biometric consistency features improve explainable attack detection on WUSTL-EHMS-2020.

**Built.** A leakage-free pipeline, a consistency feature transformer, four feature setups, five classifiers, repeated evaluation (500 runs), repeated hold-out (360 runs), SHAP, statistical tests, a leakage demonstration and a nine-module application.

| XGBoost, 25 folds | MCC | Attack recall | Attack F1 | Accuracy |
|---|---|---|---|---|
| S1: network | 0.453 | 0.688 | 0.522 | 0.842 |
| S2: network + biometric | 0.728 | 0.768 | 0.762 | 0.940 |
| S3: proposed | 0.703 | 0.733 | 0.740 | 0.935 |
| S4: extension | 0.452 | 0.911 | 0.487 | 0.759 |

**Findings.**

1. Main method: the consistency features gave no significant improvement on S2. With XGBoost S3 was lower (MCC difference -0.024, Holm p = .022), a drop that appears to depend on how residuals are computed; Random Forest was not significantly different (+0.019, Holm p = .140).
2. Added check (all residuals computed alike, run after the main results): XGBoost S3 matched S2 (+0.003); Random Forest (+0.052) and SVM (+0.023) improved significantly; Logistic Regression was lower (-0.028). No version was significantly better than XGBoost S2.
3. Network features do not predict vital signs on this dataset (R² about zero), so the premise behind the features is not supported.
4. Data Alteration is detected almost always; Spoofing is the difficult attack.
5. Keeping identifiers gives a perfect but meaningless (LEAKY) score.
6. Consistency features made XGBoost slower (0.007 to 0.090 ms per record in a batch).

**Limitations.** One testbed, two attack types, and sequential records that random folds can split between training and testing.
