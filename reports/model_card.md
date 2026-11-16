# Model card: telco-churn

- Model version: `telco-churn-20261116-d9b7619d`
- Trained (UTC): 2026-11-16T02:42:37Z
- Champion: **logreg**. Reason: simpler model; its CV log loss 0.4142 is within 1 SE of the best (lightgbm: 0.4109 + 0.0066).
- Parameters: `{'C': 1.0}`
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
| logreg (champion) | 0.843 (0.822 to 0.865) | 0.634 (0.581 to 0.688) | 0.420 (0.391 to 0.448) | 0.138 (0.128 to 0.147) | 0.021 (0.018 to 0.047) |
| lightgbm | 0.849 (0.829 to 0.870) | 0.663 (0.612 to 0.717) | 0.412 (0.384 to 0.440) | 0.134 (0.124 to 0.144) | 0.031 (0.020 to 0.051) |
| prevalence baseline | 0.500 | 0.265 | 0.579 | 0.195 | - |

Paired difference logreg minus lightgbm: ROC AUC -0.006 (-0.013 to 0.000), log loss 0.007 (-0.000 to 0.015). An interval that includes 0 means that the test set cannot separate the two models.

## Decision threshold: 0.3821 (policy `max_f1`, selected on validation data)

- Precision 0.564 (0.520 to 0.609), recall 0.684 (0.640 to 0.733), F1 0.618 (0.580 to 0.658)
- Confusion matrix (test): TP 256, FP 198, FN 118, TN 837

## Slices (test set)

| Slice | n | Positive rate | ROC AUC | Recall |
|---|---|---|---|---|
| gender=Female | 687 | 0.281 | 0.839 (0.806 to 0.869) | 0.684 (0.617 to 0.749) |
| gender=Male | 722 | 0.251 | 0.846 (0.817 to 0.875) | 0.685 (0.615 to 0.752) |
| SeniorCitizen=0.0 | 1187 | 0.233 | 0.843 (0.820 to 0.864) | 0.645 (0.592 to 0.700) |
| SeniorCitizen=1.0 | 222 | 0.441 | 0.783 (0.724 to 0.841) | 0.796 (0.719 to 0.875) |

Small slices have wide intervals. Do not conclude that a difference is real unless the intervals are clearly apart.

## Conformal prediction sets (target coverage 90%)

- Measured coverage on test: 0.900 (0.884 to 0.916). Class 0: 0.965. Class 1: 0.719.
- One class: 74.5% of rows. Both classes (model is not sure): 25.5%. Empty: 0.0%.
- The guarantee is for the average of all rows. It is not a guarantee for one class or one customer.

## Profit (ASSUMED business values, not measured)

Assumptions: a kept customer is worth 500, an offer costs 50, and the offer keeps 30% of real churners. Break-even probability: 0.333.

| Strategy | Threshold | Customers targeted | Profit per 1,000 customers |
|---|---|---|---|
| configured threshold | 0.382 | 32.2% | 11,143 (8,872 to 13,485) |
| profit threshold | 0.382 | 32.2% | 11,143 (8,872 to 13,485) |
| offer to all | 0.000 | 100.0% | -10,185 (-13,700 to -6,778) |

The success rate is a causal quantity. Only an experiment can measure it (see `uplift.py`).

## Explainability (SHAP)

- Explainer: LinearExplainer (background = training mean). Units: log-odds.
- Local accuracy check: max |logit(p) - (base + sum of SHAP)| = 1.78e-15 on 1409 test rows.
- Agreement with permutation importance (Spearman rank correlation): 0.92.

| Rank | Feature | Mean abs SHAP | Permutation importance (log loss increase) |
|---|---|---|---|
| 1 | tenure | 1.1493 | 0.2152 |
| 2 | Contract | 0.5745 | 0.0412 |
| 3 | InternetService | 0.4762 | 0.0279 |
| 4 | TotalCharges | 0.4661 | 0.0327 |
| 5 | MonthlyCharges | 0.2751 | 0.0171 |
| 6 | OnlineSecurity | 0.1892 | 0.0021 |
| 7 | StreamingTV | 0.1841 | 0.0022 |
| 8 | MultipleLines | 0.1825 | 0.0016 |
| 9 | TechSupport | 0.1753 | 0.0019 |
| 10 | PaperlessBilling | 0.1542 | 0.0011 |

Grouped importance (related features as one group):

| Rank | Feature or group | Mean abs SHAP |
|---|---|---|
| 1 | tenure_and_charges | 0.8074 |
| 2 | Contract | 0.5745 |
| 3 | InternetService | 0.4762 |
| 4 | OnlineSecurity | 0.1892 |
| 5 | StreamingTV | 0.1841 |
| 6 | MultipleLines | 0.1825 |

Interactions: none. A linear model has no interactions by design.

## Limits

- SHAP values describe how the model uses its inputs. They are not causal effects.
- Correlated features share credit. The split between them is not reliable.
- The intervals show test-set sampling error only (one split, one training run).
- The data is a public sample. Performance on your population can be different.
