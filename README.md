# churn-ml

A config-driven system for binary classification on tabular data. It trains, measures,
explains (SHAP), serves, and monitors a model. The example problem is customer churn
(IBM Telco sample, 7,043 rows).

## Measured results

Source: `reports/metrics.json` and `reports/model_card.md`. Test set = 1,409 rows, used one
time. Intervals = 95% percentile bootstrap, 2,000 resamples.

| Model | ROC AUC | PR AUC | Log loss | Brier | ECE |
|---|---|---|---|---|---|
| Logistic regression (champion) | 0.843 (0.822 to 0.865) | 0.634 (0.581 to 0.688) | 0.420 (0.391 to 0.448) | 0.138 (0.128 to 0.147) | 0.021 |
| LightGBM | 0.849 (0.829 to 0.870) | 0.663 (0.612 to 0.717) | 0.412 (0.384 to 0.440) | 0.134 (0.124 to 0.144) | 0.031 |
| Prevalence baseline | 0.500 | 0.265 | 0.579 | 0.195 | - |

Paired difference, logistic regression minus LightGBM (same resamples):

| Metric | Difference | 95% interval | Includes 0? |
|---|---|---|---|
| ROC AUC | -0.006 | -0.013 to 0.000 | yes |
| Log loss | +0.007 | -0.000 to 0.015 | yes |
| PR AUC | -0.029 | -0.047 to -0.011 | no |
| Brier | +0.003 | 0.001 to 0.006 | no |

**Interpretation.** The two models are almost equal. The selection rule (one standard error,
on cross-validated log loss, training rows only) selected logistic regression because it is
simpler. On the test set LightGBM is a small quantity better on PR AUC and Brier score. If
precision for the highest-risk customers is important to you, use LightGBM:
`python -m churn_ml.train --champion lightgbm`. Results for that run are in
`reports_lightgbm/`.

At the threshold 0.382 (maximum F1 on validation data): precision 0.564, recall 0.684,
F1 0.618. Confusion matrix: TP 256, FP 198, FN 118, TN 837.

Other measured checks:

| Check | Result |
|---|---|
| Repeatability | 2 full runs gave identical `metrics.json` (metadata excluded) |
| SHAP local accuracy | max error 1.8e-15 (linear), 1.1e-14 (LightGBM), 1,409 rows |
| SHAP rank vs permutation importance | Spearman 0.92 (linear), 0.89 (LightGBM) |
| API latency, 1 row, sequential, 2-CPU sandbox | `/predict` p50 22 ms, p95 26 ms; `/explain` p50 31 ms, p95 43 ms |
| Drift monitor, unchanged batch (n = 1,500) | max PSI 0.008, status ok, exit code 0 |
| Drift monitor, batch with 2 changed features | both features found, max PSI 2.35, exit code 1 |
| Tests | 38 passed; `ruff` clean |

Not tested: the Docker image, `docker-compose.yml`, and the GitHub Actions workflow. No
Docker daemon was available in the build environment. Do a build before you use them.

## Quick start

```bash
make install        # Python 3.11 or later
make train          # downloads data, checks the checksum, writes models/ and reports/
make test
make serve          # API on port 8000, docs at /docs
make monitor        # drift report from the API log; exit code 1 = alert
make mlflow         # experiment UI on port 5000
```

```bash
curl -X POST localhost:8000/explain -H 'content-type: application/json' \
  -d '{"top_k": 3, "instances": [{"tenure": 2, "MonthlyCharges": 85.5, "Contract": "Month-to-month"}]}'
```

Batch scoring: `python -m churn_ml.predict --input rows.csv --output scored.csv --explain`

## Use your own data

1. Edit `data` in `configs/config.yaml`: file path, target, labels, numeric and categorical
   columns. Remove `url` and `sha256`, or set them for your file.
2. Run `make train`. Read `reports/model_card.md`.
3. Set `threshold.policy: min_cost` with your real costs of a false negative and a false
   positive. The default (maximum F1) is not a business decision.

No code change is necessary for a different binary tabular problem.

## Design

| Part | File | Function |
|---|---|---|
| Config | `config.py` | One typed YAML file. Unknown keys are refused. |
| Data | `data.py` | Checksum, type coercion, pandera validation, stratified split. `coerce_features` is used by training and serving, to prevent skew. |
| Models | `models.py` | Logistic regression and LightGBM. Search with 5-fold CV. One-standard-error selection. |
| Metrics | `metrics.py` | Bootstrap intervals, paired differences, ECE, threshold selection. |
| SHAP | `explain.py` | TreeExplainer or LinearExplainer. One-hot columns are added back to the original feature. |
| Training | `train.py` | Full run, bundle, reports, MLflow run. |
| API | `serve.py` | `/predict`, `/explain`, `/model-info`, `/health`, `/metrics` (Prometheus). Input warnings. JSONL prediction log. |
| Monitor | `monitor.py` | PSI for each feature and for the score. |

Data use: cross-validation and model selection use training rows only. The threshold uses
validation rows only. Test rows are used one time, for the final numbers.

## How to read the SHAP output

- Units are log-odds. `logit(probability) = base_value + sum of SHAP values`. The tests
  make sure that this is true.
- A SHAP value shows how the model uses an input. It is not a causal effect. Do not tell a
  customer "change X and the result changes by Y" from a SHAP value.
- `tenure`, `MonthlyCharges`, and `TotalCharges` are strongly related (total is
  approximately tenure x monthly). The two models divide credit between them differently:
  the linear model ranks `tenure` first, LightGBM ranks `Contract` first. Both have almost
  the same accuracy. Thus a feature ranking is a property of one model, not of the data.
- The linear explainer assumes independent features. The tree explainer uses the
  "tree path dependent" value function. They answer slightly different questions.

Research on these limits (each reference was checked):

- Established method: Lundberg and Lee (2017), "A Unified Approach to Interpreting Model
  Predictions", NeurIPS 30. Lundberg et al. (2020), "From local explanations to global
  understanding with explainable AI for trees", Nature Machine Intelligence 2, 56-67,
  doi:10.1038/s42256-019-0138-9.
- Critique: Kumar et al. (2020), "Problems with Shapley-value-based explanations as feature
  importance measures", ICML, PMLR 119:5491-5500. They show that the mathematical choices
  behind Shapley feature importance cause problems, and that the fixes need causal reasoning.
- Critique: Huang and Marques-Silva (2024), "On the failings of Shapley values for
  explainability", International Journal of Approximate Reasoning 171, 109112,
  doi:10.1016/j.ijar.2023.109112. They prove that classifiers exist where SHAP scores rank
  an irrelevant feature above a relevant one. How frequently this occurs in practical
  models is less clear.

## Limits of the measured results

- One dataset, one split, one seed. The intervals show test-set sampling error only. They
  do not show variance between splits or between training runs.
- The data is a public sample with no dates. A random split cannot show performance decay
  with time. For real use, split by time (train on old rows, test on new rows).
- The fold standard error in the selection rule is too small, because folds share rows.
  The rule is a heuristic.
- ECE with 10 bins has a positive bias on small samples.
- The slice results (gender, senior citizen) are descriptive. The senior group has 222 test
  rows and a wide interval. This is not a fairness audit.
- PSI limits (0.2) are a rule of thumb with no statistical basis. PSI finds a change in the
  inputs. It does not tell you that accuracy decreased; for that you need new labels.
- Latency was measured in a small sandbox with sequential requests. Measure it again on your
  hardware and with concurrent load.

## Before production

- The model bundle and the MLflow model use pickle. Load them only from a store that you
  control.
- The API has no authentication and no rate limit. Put it behind your gateway.
- The prediction log contains input features. Apply your privacy and retention rules.
- Check the licence of the sample data before you use it for more than a demonstration.
- Add a retraining trigger and a label-based performance check when real labels arrive.
