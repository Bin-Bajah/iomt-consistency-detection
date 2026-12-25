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

1. The consistency features did not improve on S2. S3 was significantly worse with XGBoost (MCC difference -0.024, Holm p = .022) and not significantly different with Random Forest (+0.019, p = .140).
2. Network features do not predict vital signs on this dataset (R² about zero), so the premise behind the features is not supported.
3. Data Alteration is detected almost always; Spoofing is the difficult attack.
4. Keeping identifiers gives a perfect but meaningless (LEAKY) score.
5. Consistency features made XGBoost slower (0.007 to 0.090 ms per record in a batch).

**Limitations.** One testbed, two attack types, and sequential records that random folds can split between training and testing.
