# Model card: telco-churn

- Model version: `telco-churn-20261116-dd6c56b0`
- Trained (UTC): 2026-11-16T02:44:29Z
- Champion: **lightgbm**. Reason: forced by config (selection.rule=lightgbm).
- Parameters: `{'colsample_bytree': 0.7361074625809747, 'learning_rate': 0.014308552498147852, 'min_child_samples': 87, 'n_estimators': 742, 'num_leaves': 4, 'reg_lambda': 3.2325187912825033, 'subsample': 0.6943939678995823}`
- Data: 7043 rows, positive rate 0.265, sha256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- Split: train 4225 / validation 1409 / test 1409 (stratified, seed 42)

## Selection (cross-validation on the training part only)

| Model | CV log loss (mean, SE) | CV ROC AUC |
|---|---|---|
| logreg | 0.4142 (SE 0.0066) | 0.8482 |
| lightgbm | 0.4109 (SE 0.0066) | 0.8504 |

## Test results (used one time; value and 95% bootstrap interval, 2000 resamples)

| Model | ROC AUC | PR AUC | Log loss | Brier | ECE |
|---|---|---|---|---|---|
| logreg | 0.843 (0.822 to 0.865) | 0.634 (0.581 to 0.688) | 0.420 (0.391 to 0.448) | 0.138 (0.128 to 0.147) | 0.021 (0.018 to 0.047) |
| lightgbm (champion) | 0.849 (0.829 to 0.870) | 0.663 (0.612 to 0.717) | 0.412 (0.384 to 0.440) | 0.134 (0.124 to 0.144) | 0.031 (0.020 to 0.051) |
| prevalence baseline | 0.500 | 0.265 | 0.579 | 0.195 | - |

Paired difference lightgbm minus logreg: ROC AUC 0.006 (-0.000 to 0.013), log loss -0.007 (-0.015 to 0.000). An interval that includes 0 means that the test set cannot separate the two models.

## Decision threshold: 0.3628 (policy `max_f1`, selected on validation data)

- Precision 0.581 (0.536 to 0.624), recall 0.722 (0.674 to 0.770), F1 0.644 (0.606 to 0.681)
- Confusion matrix (test): TP 270, FP 195, FN 104, TN 840

## Slices (test set)

| Slice | n | Positive rate | ROC AUC | Recall |
|---|---|---|---|---|
| gender=Female | 687 | 0.281 | 0.848 (0.815 to 0.877) | 0.699 (0.633 to 0.763) |
| gender=Male | 722 | 0.251 | 0.852 (0.823 to 0.880) | 0.746 (0.676 to 0.807) |
| SeniorCitizen=0.0 | 1187 | 0.233 | 0.851 (0.828 to 0.871) | 0.688 (0.637 to 0.742) |
| SeniorCitizen=1.0 | 222 | 0.441 | 0.787 (0.733 to 0.842) | 0.816 (0.740 to 0.893) |

Small slices have wide intervals. Do not conclude that a difference is real unless the intervals are clearly apart.

## Conformal prediction sets (target coverage 90%)

- Measured coverage on test: 0.912 (0.897 to 0.927). Class 0: 0.972. Class 1: 0.746.
- One class: 74.2% of rows. Both classes (model is not sure): 25.8%. Empty: 0.0%.
- The guarantee is for the average of all rows. It is not a guarantee for one class or one customer.

## Profit (ASSUMED business values, not measured)

Assumptions: a kept customer is worth 500, an offer costs 50, and the offer keeps 30% of real churners. Break-even probability: 0.333.

| Strategy | Threshold | Customers targeted | Profit per 1,000 customers |
|---|---|---|---|
| configured threshold | 0.363 | 33.0% | 12,243 (10,007 to 14,833) |
| profit threshold | 0.363 | 33.0% | 12,243 (10,007 to 14,833) |
| offer to all | 0.000 | 100.0% | -10,185 (-13,700 to -6,778) |

The success rate is a causal quantity. Only an experiment can measure it (see `uplift.py`).

## Explainability (SHAP)

- Explainer: TreeExplainer (tree_path_dependent). Units: log-odds.
- Local accuracy check: max |logit(p) - (base + sum of SHAP)| = 1.07e-14 on 1409 test rows.
- Agreement with permutation importance (Spearman rank correlation): 0.89.

| Rank | Feature | Mean abs SHAP | Permutation importance (log loss increase) |
|---|---|---|---|
| 1 | Contract | 0.7519 | 0.0791 |
| 2 | tenure | 0.4140 | 0.0539 |
| 3 | MonthlyCharges | 0.2549 | 0.0082 |
| 4 | InternetService | 0.2436 | 0.0088 |
| 5 | OnlineSecurity | 0.2138 | 0.0055 |
| 6 | TechSupport | 0.1583 | 0.0029 |
| 7 | PaymentMethod | 0.1398 | 0.0007 |
| 8 | TotalCharges | 0.1302 | 0.0094 |
| 9 | MultipleLines | 0.1170 | 0.0010 |
| 10 | PaperlessBilling | 0.1113 | 0.0009 |

Grouped importance (related features as one group):

| Rank | Feature or group | Mean abs SHAP |
|---|---|---|
| 1 | Contract | 0.7519 |
| 2 | tenure_and_charges | 0.5328 |
| 3 | InternetService | 0.2436 |
| 4 | OnlineSecurity | 0.2138 |
| 5 | TechSupport | 0.1583 |
| 6 | PaymentMethod | 0.1398 |

Interactions (500 rows): 24.7% of the total mean absolute attribution is interaction between features.

| Pair | Mean abs interaction |
|---|---|
| InternetService x Contract | 0.0938 |
| tenure x Contract | 0.0741 |
| tenure x OnlineSecurity | 0.0387 |
| tenure x PaperlessBilling | 0.0332 |
| tenure x InternetService | 0.0283 |

## Limits

- SHAP values describe how the model uses its inputs. They are not causal effects.
- Correlated features share credit. The split between them is not reliable.
- The intervals show test-set sampling error only (one split, one training run).
- The data is a public sample. Performance on your population can be different.
