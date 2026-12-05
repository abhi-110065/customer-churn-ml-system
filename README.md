# Mini-Production ML System: Cost-Aware Customer Churn

**BITS Pilani WILP - MSc Machine Learning Model Engineering, Graded Assignment 1.**  This project aims to demonstrate the complete ML lifecycle, not to maximize raw classification accuracy. The current distributed results use the checksum-verified **IBM Telco Customer Churn sample dataset**. A separate synthetic fixture is retained only for regression tests and monitoring experiments.

[![Verified implementation CI](https://img.shields.io/badge/CI-67028e2%20passed-brightgreen)](https://github.com/abhi-110065/customer-churn-ml-system/actions/runs/47514794586)

## Quick start

From the repository root with Python 3.13 and a virtual environment activated:

```bash
python -m pip install -r requirements.txt
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

The included checksum-verified model serves immediately; training is not required. See §5 for environment setup, §6 for example requests and §7 for experiments.

## 1. Business question and scope

Predict the likelihood of `Churn == Yes` for a customer using recorded contract, service, and billing attributes. The API returns an explicitly uncalibrated risk score and a cost-tuned binary decision (or a flagged fallback with no decision). A 1 false-positive : 5 false-negative cost ratio is a **hypothetical classroom scenario** and must not be interpreted as money or a real telco's retention costs.

The IBM file is cross-sectional, with no trustworthy observation/prediction dates: this project evaluates association with *observed churn*, **not validated next-month forecasting**. Full real deployment would require time-stamped prospective labels, a causally defensible feature availability window, consent/privacy controls, fairness review, and a time-based holdout.

IBM was chosen for its small, publicly accessible, checksum-pinned tabular sample; a dated event-history dataset such as KKBox would support a better temporal design but require a different data pipeline. Temporal validation is an explicit deployment requirement.

## 2. Authoritative data acquisition and attribution

- Publisher/source: [IBM archived sample repository](https://github.com/IBM/telco-customer-churn-on-icp4d), under an Apache-2.0 repository license.
- CSV: [`data/Telco-Customer-Churn.csv`](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).
- Automated raw URL: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`.
- Expected source-file SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- The loader checks file SHA-256 **before modeling**; if the upstream version changes, it stops rather than silently mixing datasets.
- Raw CSV is not in Git. The loader downloads automatically when internet is available for training or diagnostics. If offline, save the exact CSV to `data/raw/Telco-Customer-Churn.csv`. Serving uses the included model without the CSV.
- This repository does not assert that all real-world data rights, consent requirements or sensitive-attribute fairness issues have been resolved for commercial deployments.

## 3. Architecture

![System diagram](reports/figures/system_architecture.png)

1. Verify CSV checksum, exact schema, missingness and `customerID` uniqueness.
2. Stratify into 70% train / 15% validation / 15% untouched test using seed 42. `customerID` and `Churn` are excluded from modeling.
3. Fit all numeric imputers/scalers and category imputers/encoders inside `Pipeline(ColumnTransformer(...), classifier)` **on train only**.
4. Compare prior dummy, class-weighted logistic regression, and class-balanced random forest using validation AP, ROC-AUC, F1-macro and recall.
5. Select the model and cost-minimizing threshold **on validation data** (FP=1; FN=5); evaluate the selected pipeline **once** on test.
6. Serialize exact fitted pipeline and threshold; serve with FastAPI and verified artifact hash. Capture latency and monitor drift against train-only feature distributions.

**Caveats:** `TotalCharges` is correlated with tenure by design, but this is not automatically leakage; valid deployment requires verifying that it is observable when the score is requested. `customerID` is an identifier and is excluded. No temporal split can be claimed without event dates. The error costs are hypothetical, not estimates of intervention benefit. Threshold selection and model selection on the same validation sample may induce optimistic validation cost; independent prospective validation would be needed.

## 4. Project layout

```
customer-churn-ml-system/
  README.md, requirements.txt, .gitignore
  data/raw/                 # fetched IBM CSV, gitignored; synthetic demo locally only
  src/data_pipeline.py      # verified download, audit, stratified split
  src/train.py              # 3 pipelines, validation threshold, frozen test, artifacts
  src/evaluate.py           # PR, ROC, F1, costs, figures
  src/monitoring.py         # numeric PSI/KS; categorical TVD & unseen rate
  serving/schemas.py        # Pydantic input/output contracts
  serving/app.py            # GET /health, POST /predict
  serving/benchmark.py      # live sequential HTTP timings, CSV + JSON
  serving/load_benchmark.py # concurrent HTTP and robustness tests
  tests/                    # automated tests incl. startup failure and API behavior
  scripts/extended_evaluation.py  # validation diagnostics and EDA
  scripts/reviewer_diagnostics.py  # training CV and calibration challengers
  scripts/profile_workers.py      # one/two worker resource profiling
  scripts/                  # fixture, diagrams, report builder and audit
  docs/                     # feature rationale
  .github/workflows/        # CI checks
  artifacts/                # Joblib + model and schema JSON
  reports/metrics/          # actual outputs of local runs
  reports/figures/          # model, architecture, monitoring figures
  reports/report_source/    # editable narrative and rubric audit
```

## 5. Setup (Python 3.13 recommended; tested on Linux Python 3.13.5)

From the repository root. **Windows PowerShell:**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

**macOS / Linux shell:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

The exact evaluated `artifacts/pipeline.joblib` is included and checksum-verified at startup; no training or raw CSV is needed to serve. SHA-256: `6540a2b15bce7a6df91d99fc876736704096dd8d1258d414695fb12b6c3e296d`. To reproduce training in a separate working copy, `python -m src.train` downloads the IBM CSV if absent, verifies its checksum, and regenerates the fitted pipeline, metadata and evaluation outputs. Do not overwrite the published evidence snapshot. The shell commands above are **instructions, not verification that Windows was tested**; direct execution was performed in Linux with Python 3.13.5.

### Local synthetic-mode engineering demo (NO IBM performance claims)

When the IBM CSV is unavailable, only validate the code path:

```bash
python -m scripts.generate_synthetic_fixture
python -m src.train --data data/raw/SYNTHETIC_DEMO_NOT_IBM.csv --demo-synthetic
python -m pytest -q
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

The demo is artificial and uses a different, invented target-generating mechanism. The emitted metadata always labels it `synthetic_demo_NOT_IBM`. **Never cite its evaluation metrics as performance on real Telco data.**

## 6. API contract

`GET /health`: HTTP 200 when the artifact checksum, schema and model load correctly, otherwise HTTP 503.

`POST /predict`: JSON object with **19 feature fields**; numeric `SeniorCitizen` (0/1), `tenure` (0..150), `MonthlyCharges` (0..10,000), optional/nullable `TotalCharges` (0..1,000,000), and 15 nonblank categorical fields. Unknown categories are accepted and transformed with `OneHotEncoder(handle_unknown='ignore')`, with production unseen-rate alerts. Extra fields or malformed payload return HTTP 422. Response (normal): `risk_score` in [0,1], `churn_prediction`, `threshold`, `model_version`, `fallback=false`, `score_type=uncalibrated_model_score`. This replaces the earlier `churn_probability` field in API v1.1. The risk score is not a calibrated individual probability. Default scoring failure returns HTTP 503. Optional degraded mode: set `FALLBACK_PRIOR=0.26536822884966527` (1308/4929 from training only) before startup. A scoring or artifact failure then returns HTTP 200 with `fallback=true`, `score_type=configured_training_prior`, `model_version=fallback-prior-v1`, and null threshold/decision; clients must route these cases to review, never treat them as ordinary scores. `/health` remains 503 when the artifact is unavailable. Invalid requests remain 422.

The following tested sample payload is stored in `serving/benchmark.py`. **PowerShell:**

```powershell
$body = @{ SeniorCitizen=0; tenure=12; MonthlyCharges=70.5; TotalCharges=846.0; gender='Female'; Partner='Yes'; Dependents='No'; PhoneService='Yes'; MultipleLines='No'; InternetService='Fiber optic'; OnlineSecurity='No'; OnlineBackup='Yes'; DeviceProtection='No'; TechSupport='No'; StreamingTV='Yes'; StreamingMovies='Yes'; Contract='Month-to-month'; PaperlessBilling='Yes'; PaymentMethod='Electronic check' } | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/predict' -Method Post -ContentType 'application/json' -Body $body
```

**Bash/portable curl:**

```bash
curl -s http://127.0.0.1:8000/health
python -c "import requests; from serving.benchmark import EXAMPLE; print(requests.post('http://127.0.0.1:8000/predict',json=EXAMPLE).json())"
```

Production code loads the model **once on startup**, verifies its SHA-256, and does not execute notebook/training steps. Only load locally trusted Joblib files; `joblib.load()` is not safe for untrusted binaries.

## 7. Evaluation, benchmarking and testing

Model evaluation artifacts: `reports/metrics/evaluation.json`, `data_audit.json`, `split_manifest.json`, `reports/figures/validation_pr.png`, `test_confusion.png`, and grouped `test_error_analysis.json`.

In a second terminal while API is running:

```bash
python -m serving.benchmark --url http://127.0.0.1:8000/predict --requests 120 --warmup 12
python -m pytest -q
```

Benchmark outputs: `reports/metrics/benchmark_raw.csv`, `benchmark_summary.json`; includes actual HTTP latency p50/p95/p99, mean, throughput, counts and runtime environment. Warm-up requests are excluded from metrics. This is **sequential, single-client, local-loopback benchmarking**, not load testing under concurrency or a production cluster. Tests are in `tests/`; optional JUnit XML generation:

```bash
python -m pytest -q --junitxml=reports/metrics/pytest_results.xml
python -m scripts.check_project
```

After retraining in a separate working copy, restart the service and rerun all benchmarks against the regenerated model. Do not mix artifact versions.

The original frozen IBM model and test metrics are unchanged. Run `python -m scripts.extended_evaluation` with the canonical CSV and frozen artifact to reproduce training-only category EDA and validation-only Recall@Precision, Brier score/reliability, AP bootstrap interval, permutation importance and hypothetical cost sensitivity. These diagnostics do not alter the model or threshold. Model checksum and split ID digests are checked before analysis.

While the API is running, execute `python -m serving.load_benchmark --url http://127.0.0.1:8000/predict`. Four closed-loop client configurations (1/5/10/20, 200 measured requests each, 12 warm-ups each) plus 120 repeated robustness requests are recorded in `reports/metrics/load_benchmark.json` and `load_benchmark_raw.csv`. Identical request payloads do not establish realistic capacity; throughput includes client setup. Request middleware emits JSON route, method, status, request ID and latency without payloads. This is local logging, not deployed observability. The reviewed implementation commit `67028e2` passed [GitHub Actions run 47514794586](https://github.com/abhi-110065/customer-churn-ml-system/actions/runs/47514794586), including both diagnostic scripts. This is evidence for that exact commit; later changes require their own run.

### Model selection and calibration

The original LR and RF both achieved validation cost 472; the forest won on AP (0.62860 vs 0.62411), a small and not necessarily meaningful advantage. The original tested forest remains frozen. A post-freeze 3-fold stratified grid search on training only compared LR C={0.1,1,10} and RF depth={6,12}, min leaf={4,12}, scored by AP. Selected CV means (SD): LR 0.65870 (0.02072), RF 0.66242 (0.02017). Sigmoid calibration fitted via training-only CV improved validation Brier scores to 0.14095 (LR) and 0.13821 (RF); thresholds reselected on validation were 0.15 and 0.17 respectively, both costing 475. Prefer LR as the simpler challenger under this tie; neither challenger is promoted or evaluated on the already-used test set. Details: `reports/metrics/reviewer_diagnostics.json`. The numeric training EDA is in `reports/figures/numeric_eda.png`. At the next prospective-data checkpoint, compare calibrated LR in shadow mode against the frozen forest and promote LR only if fresh labeled evaluation meets the predefined cost, calibration and reliability gates.

Throughput decreases at higher concurrency despite zero HTTP failures. A plausible explanation is that synchronous FastAPI scoring runs in a thread pool on one Uvicorn worker, competing for Python execution, pandas/scikit-learn preprocessing, CPU and scheduling; client setup also contributes. The paired worker experiment in this section measures resource usage but does not isolate the causal mechanism.

### Worker resource profiling

Run `python -m scripts.profile_workers` with the included model and pinned dependencies. This starts isolated one- and two-worker servers sequentially, each with 20 clients, 12 warm-ups and 200 measured requests. The process-tree CPU and summed RSS are sampled every 0.1 s across warm-up and load, including client setup. CPU is percent of one logical core; RSS can double-count shared pages.

| Workers | Success | p95 (ms) | Requests/s | Mean CPU (% one core) | Peak summed RSS (MiB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 200/200 | 423.84 | 80.59 | 106.0 | 193.2 |
| 2 | 200/200 | 235.15 | 124.88 | 181.0 | 638.2 |

Raw samples and request timings: `reports/metrics/worker_profile.json`. A single local run supports a throughput/memory trade-off, not a causal GIL diagnosis or a production capacity claim.

## 8. Drift prototype and incident playbook

![Monitoring diagram](reports/figures/monitoring_architecture.png)

Example, using the **synthetically altered** demo window against the current IBM training reference:

```bash
python -m src.monitoring --reference artifacts/drift_reference.json --csv data/fixtures/SYNTHETIC_DRIFT_ALTERED.csv --out reports/metrics/drift_synthetic_experiment.json --synthetic-demo
```

Reference bins and category proportions were fitted on **training data only**. Monitor PSI (frozen quantile binning with epsilon smoothing), two-sample KS, category Total Variation Distance, new-category rate, missingness, schema rejects; use stable nonempty windows (suggest >=100). Example investigation alerts are PSI >= 0.20, KS >= 0.20, TVD >= 0.20, unseen >=5%, missingness +5 percentage points. They are **illustrative**, not empirically calibrated for real operations. Even a flagged distribution shift does not prove concept drift.

For actual operations: input/schema checks and error rates daily (API/ops owner); distribution metrics weekly (data owner); and *label-dependent* PR-AUC, recall, precision, calibration, retention outcomes after delayed outcomes arrive (ML/model owner). An alert starts source investigation and root-cause analysis; retrain only after label-quality checks and holdout comparisons. On artifact loss/failure, report 503 by default; optionally emit the explicitly flagged training-prior fallback with no action. Queue for review and alert operations. Open a retraining investigation if labeled AP on a complete 30-day cohort (at least 100 records and both classes) falls more than 0.05 below the frozen test reference 0.6575 or PSI is >=0.25 for two consecutive weekly windows (n>=100 each). Escalate sustained p95/p99 increases or 5xx bursts; label-free PSI cannot by itself validate model quality.

**Rollback:** retain a versioned, trusted prior artifact directory; suspend promotion on sustained errors or latency degradation, restore the previous pipeline/metadata/schema/reference bundle atomically, restart, verify `/health` and compare a known smoke payload. Do not load untrusted serialized files. Revalidate score-time feature availability and calibration before production use.

## 9. Reproducing the evidence

The public report (`reports/MLME_Technical_Report.pdf`) and editable narrative describe the measured experiment. Run the diagnostic scripts in a separate working copy with the canonical dataset available; rerun benchmarks against the same model version before regenerating a report.

```bash
python -m scripts.extended_evaluation
python -m scripts.reviewer_diagnostics
python -m scripts.create_diagrams
python -m scripts.build_report
```

See `reports/report_source/rubric_checklist.md` for evidence references. The submitted personal PDF and student identifier are excluded from this public repository.

## 10. Known limitations and integrity

- I obtained the canonical raw CSV manually and verified its SHA-256 before training. IBM training and matching HTTP benchmarking were executed.
- All 34 automated regression and IBM artifact integration tests passed on Linux 3.13.5; Windows is *not verified*.
- No company intervention-cost records, timestamps, prospective live traffic, protected-group audit or causal uplift measurements exist.
- Model selection and decision-threshold tuning share the validation partition; monitor overfitting/threshold stability with prospective data.
- Batch deployments, auth, rate limiting, TLS, production concurrency scaling, storage infrastructure and durable metric aggregation are not implemented in this local academic demo.
- Dataset data rights and operational policies must be reassessed before real customer data is used.

**Third-party credit:** IBM example data repository; NumPy, Pandas, Scikit-learn, SciPy, FastAPI, Pydantic, Joblib, HTTPX, Pytest, Matplotlib and ReportLab. See the applicable projects' licenses for their full terms.

