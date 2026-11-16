# churn-ml

A production ML system for customer churn. It has three connected parts:

1. **Churn prediction.** Who will leave? (classifier, SHAP explanations, conformal sets)
2. **Uplift model.** Whom will an offer keep? (T-learner on randomised campaign data, SHAP of the benefit)
3. **Profit decision.** `POST /decide` gives "offer" or "no offer": offer if benefit x value > cost.

Around them: CI, CD, scheduled retraining, quality gates for both models, model registry,
shadow model, drift and label monitoring, Kubernetes manifests, and alert rules.

Data: the IBM Telco sample (7,043 real customers). No public randomised retention campaign
exists for it, so the EFFECT OF THE OFFER IS SIMULATED on the real customers. A second,
public randomised-promotion dataset (84,534 rows) is an independent check of the uplift code.

## Uplift and profit decisions: measured results

Method: T-learner (two LightGBM models), 5-fold cross-fitting, so each row is scored by
models that did not see it. Profit of a targeting rule is estimated with inverse probability
weighting, which is valid because treatment was random. Intervals: 95% bootstrap, 1,000
resamples. They do not include the variance of model training.

### A. Telco customers, simulated offer effect (`reports/uplift.json`)

Business inputs (assumed): a kept customer is worth 500, an offer costs 50.
Churn rate: 26.8% with no offer, 19.3% with the offer.

| Targeting rule | Customers targeted | Profit gain per 1,000 customers, against no offers |
|---|---|---|
| Offer to all | 100% | -12,744 (-22,757 to -3,220) |
| Top 30% by churn-risk score | 30% | 15,239 (7,785 to 22,694) |
| Top 30% by uplift | 30% | 12,339 (5,899 to 18,897) |
| Uplift profit rule (`/decide`) | 31.7% | 11,974 (5,410 to 18,796) |

| Ranking quality (Qini, 0 = random) | Value |
|---|---|
| Uplift model | 0.0215 (0.0159 to 0.0273) |
| Churn-risk score | 0.0221 (0.0168 to 0.0277) |
| Random | -0.0060 (-0.0115 to -0.0000) |

### B. Public randomised-promotion data (`reports_starbucks/uplift.json`)

Business inputs from the exercise text: a purchase is worth 10, a promotion costs 0.15.
Purchase rate: 0.76% with no promotion, 1.70% with the promotion.

| Targeting rule | Customers targeted | Profit gain per 1,000 customers, against no promotions |
|---|---|---|
| Promotion to all | 100% | -55.5 (-70.5 to -41.7) |
| Top 30% by response score | 30% | 19.3 (8.8 to 29.1) |
| Top 30% by uplift | 30% | 19.5 (10.0 to 29.6) |
| Uplift profit rule | 32.3% | 20.8 (10.7 to 31.1) |

Qini: uplift model 0.0028 (0.0023 to 0.0032), response score 0.0027 (0.0022 to 0.0031),
random 0.0002 (-0.0002 to 0.0007).

### What these results show, and what they do not show

- **Targeting is necessary.** In both datasets an offer to all customers loses money, and
  each model-based rule makes money. The intervals are clearly apart from 0.
- **The uplift model is not better than the simple score here.** Profit rule minus top-30%
  score: -3,265 (-8,344 to 2,025) on Telco; +1.5 (-2.0 to 5.3) on the promotion data. Both
  intervals include 0. In the Telco simulation this is by design of my simulation: the
  offer works on customers who would leave, so risk and benefit are almost the same thing.
  Uplift models are better when the customers with the highest risk are NOT the ones whom
  the offer helps. Only your own campaign data can show which case you have.
- **The uplift model does find the negative effect.** The simulation has "sleeping dogs"
  (longer contract + electronic check: the offer causes churn). `/decide` gives such a
  customer a negative benefit and "no offer". A churn-risk score cannot show this.
- **SHAP of the benefit is exact.** benefit = base value + sum of SHAP values, max error
  1.6e-08 (Telco) and 5.0e-09 (promotion data). Top driver on Telco: `Contract`.
- **Limits.** The Telco effect is simulated: these numbers say nothing about a real offer.
  The description of the promotion dataset says that its experiment is "simulated by the
  data"; its features are anonymous and its licence is not stated, so the file is not in
  this package (the config downloads it). A T-learner can be unstable with small data.
  Correlation of the Telco uplift score with the simulated effect is only 0.52.

### Quality gate for the uplift model

`python -m churn_ml.uplift --gate` gives exit code 1 unless (a) the Qini interval of the
uplift model is above 0 and (b) the profit gain of the rule against no offers is above 0.
CI and the retraining workflow stop on exit code 1. Both gates passed in both runs.

### Decision endpoint

```bash
curl -X POST localhost:8000/decide -H 'content-type: application/json' -H 'X-API-Key: KEY' \
  -d '{"top_k": 3, "instances": [{"tenure": 14, "MonthlyCharges": 85.5, "Contract": "Month-to-month"}]}'
```

It gives the decision, the expected profit of the offer, the churn probability with and
without the offer, and the SHAP drivers of the benefit. Measured latency, 1 row with 3
drivers: p50 52 ms, p95 68 ms (2-CPU sandbox, sequential).

## CI/CD and MLOps

| Stage | File | What it does | Tested here? |
|---|---|---|---|
| CI: lint + tests | `.github/workflows/ci.yml` | `ruff`, 70 tests, coverage limit 80% (measured: 83%) | Commands yes; workflow no |
| CI: train + gates | same | Trains both models, applies both gates | Commands yes; workflow no |
| CI: image | same | Builds the image, starts the container, runs `scripts/smoke_test.py`, pushes to GHCR on `main` | Smoke test yes (local API, 11 of 11 checks); image build no |
| CD: staging | `.github/workflows/cd.yml` | Deploys the image after CI, smoke test, automatic rollback | No |
| CD: production | same | Same, after manual approval | No |
| CT: retraining | `.github/workflows/retrain.yml` | Weekly: train, gates, robustness, then a pull request with the new baseline | No |
| Kubernetes | `deploy/k8s/` | Deployment (non-root, read-only file system, probes), Service, autoscaler, staging and production overlays | No |
| Alerts | `deploy/prometheus/alerts.yml` | Error rate, latency, uncertain predictions, offer rate, no traffic | No |
| Registry | `registry.py` | `challenger` / `champion` aliases, gate before promotion, `rollback` | Promotion yes; rollback no |
| Monitoring | `monitor.py`, `performance.py` | Input drift (PSI), performance with real labels, shadow model | Yes |

The workflow files passed `actionlint` 1.7.12 with no findings, and all YAML files parse.
That is a syntax check only. I could not build the Docker image: the build environment
blocks the image registries. No GitHub runner and no Kubernetes cluster were available.
Thus you must run the image build, the three workflows, and the manifests one time and
correct what fails. Necessary settings: GitHub environments `staging` and `production`
with the secrets `KUBE_CONFIG`, `API_URL`, `API_KEY`; a Kubernetes secret
`churn-ml-api-keys`; required reviewers on `production`.

One design limit: the prediction log is a file in each pod. With more than one replica,
send the log to shared storage before you use the drift and performance monitors.

## Churn model: measured results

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
`python -m churn_ml.train --set selection.rule=lightgbm`. Results for that run are in
`reports_lightgbm/`.

At the threshold 0.382 (maximum F1 on validation data): precision 0.564, recall 0.684,
F1 0.618. Confusion matrix: TP 256, FP 198, FN 118, TN 837.

Other measured checks:

| Check | Result |
|---|---|
| Repeatability | 2 full runs with the same seed gave identical metrics (first version; the headline numbers are unchanged in this version) |
| SHAP local accuracy | max error 1.8e-15 (linear), 1.1e-14 (LightGBM), 1,409 rows |
| SHAP rank vs permutation importance | Spearman 0.92 (linear), 0.89 (LightGBM) |
| API latency, 1 row, sequential, 2-CPU sandbox | `/predict` p50 19 ms, p95 28 ms; `/explain` p50 28 ms, p95 41 ms |
| Drift monitor, unchanged batch (n = 1,500) | max PSI 0.008, status ok, exit code 0 |
| Drift monitor, batch with 2 changed features | both features found, max PSI 2.35, exit code 1 |
| Tests | 70 passed, coverage 83%; `ruff` clean |

Not tested: the Docker image, `docker-compose.yml`, the GitHub Actions workflows, the
Kubernetes manifests, and `dvc.yaml`. See "CI/CD and MLOps".

## Advanced parts: what was added and what was measured

All numbers are from files in `reports*/`. "Synthetic" = simulated data: the result shows
that the code works, and nothing about real customers.

### 1. Stronger evidence

| Part | Command | Measured result |
|---|---|---|
| Repeated runs (10 new splits, searches, models) | `make robustness` | ROC AUC: logistic 0.843 (SD 0.014), LightGBM 0.846 (SD 0.013). |
| Paired difference, LightGBM minus logistic | same | ROC AUC +0.003 (SD 0.003), LightGBM better in 9 of 10 runs. PR AUC +0.010 (SD 0.012), better in 7 of 10. |
| Selection rule | same | Logistic regression selected in 7 of 10 runs, LightGBM in 3. |
| Time-based split | `split.strategy: time` | Code and test only (synthetic dates). The sample data has no dates. |
| Quality gate | `make gate` | A model with 2 of 19 features (ROC AUC 0.698) was refused, exit code 1. |

Conclusion: the split-to-split SD of ROC AUC (0.013) is as large as the bootstrap interval
suggested. LightGBM has a small, consistent advantage in ranking. It is not large enough to
change the selection in most runs.

A limit of the gate: a LightGBM model with a monotonic constraint in the WRONG direction
(`tenure: +1`) lost only 0.002 ROC AUC and passed. The gate finds large regressions. It does
not find a wrong assumption that costs little accuracy.

### 2. Decision layer

| Part | Command | Measured result |
|---|---|---|
| Profit report | in `make train` | With the ASSUMED values (customer 500, offer 50, success 30%): 11,143 per 1,000 customers (8,872 to 13,485) with 32% targeted. Offer to all: -10,185. |
| Survival model (Cox) | `make survival` | C-index 0.855 (0.839 to 0.870) on 1,409 test rows. |
| Uplift model | `make uplift` | See the first section. |

- The profit numbers depend fully on the three assumed values. The success rate is a causal
  quantity that this data cannot give. With these values the profit threshold and the F1
  threshold are the same (0.382); with other values they will not be.
- The C-index is not comparable with ROC AUC: it is a different task. `tenure` in this
  sample is a snapshot, so the survival result is an approximation. The proportional
  hazards assumption was not tested.

### 3. More reliable explanations

| Part | Where | Measured result |
|---|---|---|
| Ranking stability, 10 runs | `reports/robustness.json` | Mean Spearman between runs: logistic 0.85, LightGBM 0.91. Top feature the same in 10 of 10 runs for each model. |
| Unstable feature | same | Logistic: `TotalCharges` rank changed from 2 to 10 (variation 57%). |
| Feature groups | `explain.groups`, `/explain` with `"grouped": true` | With `tenure_and_charges` as one group, ranks 1 and 2 are constant in all runs. Logistic mean Spearman increases to 0.89; LightGBM stays at 0.89. |
| Interactions (LightGBM) | `reports_lightgbm/model_card.md` | 24.7% of total attribution is interaction. Largest pair: `InternetService` x `Contract`. |
| Counterfactuals | `POST /counterfactual` | Logistic: for 443 of 454 positive test rows, 1 or 2 changes bring the score below the threshold. LightGBM: 465 of 465. |
| Monotonic constraint | `model.monotone: {tenure: -1}` | ROC AUC 0.8495 against 0.8492 without it. No measurable change. |

- The two models still disagree after grouping: the group is first for the logistic model,
  `Contract` is first for LightGBM. Each ranking is stable for its model. Neither is "the
  truth about the data".
- Almost all counterfactuals say "change the contract type". This is a statement about the
  model. Customers with long contracts are different people; a contract change will not
  necessarily keep a customer.

### 4. MLOps loop

| Part | Command or setting | Tested here? |
|---|---|---|
| Model registry with `challenger` and `champion` aliases | `make promote` | Yes. 3 promotions passed the gate, 1 degraded model was refused. |
| Shadow model | `SHADOW_BUNDLE_PATH` | Yes. Scores go to the log only. On 1,409 rows: score correlation 0.97, different label for 92 rows. |
| Label-based monitoring | `make performance` | Yes, as a function check: test rows through the API gave the test ROC AUC again (0.843). |
| API key | `API_KEYS` | Yes. No key = status 401. |
| Load test | `make loadtest` | Yes. See below. |
| Data versioning | `dvc.yaml` | No. |

Load test (1 row per request, 1,000 requests, 1 worker, 2-CPU sandbox, client on the same
machine):

| Concurrency | `/predict` requests/s | `/predict` p95 | `/explain` requests/s | `/explain` p95 |
|---|---|---|---|---|
| 1 | 50 | 28 ms | 34 | 41 ms |
| 8 | 31 | 335 ms | 22 | 457 ms |
| 32 | 32 | 1,286 ms | 23 | 1,739 ms |

Throughput does not increase with concurrency: one worker gives approximately 30 to 50
requests per second here, and requests wait in a queue. For more load, send rows in batches
(the API accepts 1,000 rows per request) or start more workers (`--workers N`).

### 5. Uncertainty

| Part | Setting | Measured result |
|---|---|---|
| Conformal prediction sets, 90% target | `conformal.alpha`, field `prediction_set` | Coverage on test 0.900 (0.884 to 0.916). One class for 74.5% of rows, both classes for 25.5%. |
| Platt calibration | `calibration: sigmoid` | LightGBM: ECE 0.032 against 0.031 without it; log loss 0.4123 against 0.4124. No measurable gain, so the default is `none`. |

- Coverage is correct on average, but not for each class: 0.965 for customers who stay and
  0.719 for customers who leave. If the churn class is the important one, this is a real
  weakness. A class-conditional method is the next step.
- SHAP stays exactly additive with Platt calibration (max error 9.8e-15), because the
  calibration is linear in log-odds.

## Quick start

```bash
make install        # Python 3.11 or later
make train          # downloads data, checks the checksum, writes models/ and reports/
make test           # 70 tests
make robustness     # 10 repeated runs (approximately 6 minutes)
make survival
make campaign       # simulated offer effect on the Telco customers
make uplift         # uplift model, profit policy, gate
make uplift-check   # public randomised-promotion data
make smoke          # smoke test of the running API
make gate           # compare with baselines/metrics.json
make promote        # MLflow alias "champion"
make serve          # API on port 8000, docs at /docs
make monitor        # input drift; exit code 1 = alert
make performance    # needs labels.csv (id,label)
make loadtest
```

Change one config value for one run: `python -m churn_ml.train --set selection.rule=lightgbm --tag lightgbm`

```bash
curl -X POST localhost:8000/explain -H 'content-type: application/json' \
  -d '{"top_k": 3, "grouped": true, "instances": [{"tenure": 2, "MonthlyCharges": 85.5, "Contract": "Month-to-month"}]}'
```

Batch scoring: `python -m churn_ml.predict --input rows.csv --output scored.csv --explain`

## Use your own data

1. Edit `data` in `configs/config.yaml`: file path, target, labels, numeric and categorical
   columns. Remove `url` and `sha256`, or set them for your file.
2. Run `make train`. Read `reports/model_card.md`.
3. Set `business` to your real values and `threshold.policy: max_profit`. The default
   (maximum F1) is not a business decision.
4. If your data has dates, set `split.strategy: time` and `split.time_column`.
5. Set `explain.groups`, `explain.actionable`, and `survival` for your columns, or make
   them empty.
6. For uplift, set `uplift.path` to data from a randomised campaign (columns: features,
   treatment, outcome) and remove `true_effect_column`. Do not use campaign data in which
   people selected who got the offer: the results will be wrong and the code cannot see it.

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
| Monitor | `monitor.py`, `performance.py` | PSI for each feature and for the score. Metrics with real labels. |
| Calibration | `calibrate.py` | Platt scaling and conformal prediction sets. |
| Counterfactuals | `counterfactual.py` | Smallest change of actionable features that changes the decision. |
| Robustness | `robustness.py` | Repeated runs: spread of metrics and of SHAP rankings. |
| Gate, registry | `gate.py`, `registry.py` | Refuse a worse model. MLflow aliases. |
| Survival | `survival.py` | Time to churn (Cox). |
| Uplift, decision | `uplift.py` | Effect of an offer (T-learner), profit policy, gate, SHAP of the benefit. |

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

Research on these limits (each reference was checked; the advanced parts add no new
references):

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

- One dataset. The main table is one split and one seed; its intervals show test-set
  sampling error only. The robustness run (10 repeats) adds split and training variance.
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
- The API key check is basic and there is no rate limit. Put the API behind your gateway.
- The prediction log contains input features. Apply your privacy and retention rules.
- Check the licence of the sample data before you use it for more than a demonstration.
- Add a retraining trigger and a label-based performance check when real labels arrive.
