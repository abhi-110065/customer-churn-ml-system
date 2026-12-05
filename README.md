# Mini-Production ML System: Cost-Aware Customer Churn

**BITS Pilani WILP - MSc Machine Learning Model Engineering, Graded Assignment 1.**  This project aims to demonstrate the complete ML lifecycle, not to maximize raw classification accuracy. The current distributed results use the checksum-verified **IBM Telco Customer Churn sample dataset**. A separate synthetic fixture is retained only for regression tests and monitoring experiments.

## 1. Business question and scope

Predict the likelihood of `Churn == Yes` for a customer using recorded contract, service, and billing attributes. The API returns a probability and a cost-tuned binary decision. A 1 false-positive : 5 false-negative cost ratio is a **hypothetical classroom scenario** and must not be interpreted as money or a real telco's retention costs.

The IBM file is cross-sectional, with no trustworthy observation/prediction dates: this project evaluates association with *observed churn*, **not validated next-month forecasting**. Full real deployment would require time-stamped prospective labels, a causally defensible feature availability window, consent/privacy controls, fairness review, and a time-based holdout.

## 2. Authoritative data acquisition and attribution

- Publisher/source: [IBM archived sample repository](https://github.com/IBM/telco-customer-churn-on-icp4d), under an Apache-2.0 repository license.
- CSV: [`data/Telco-Customer-Churn.csv`](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).
- Automated raw URL: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`.
- Expected source-file SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- The loader checks file SHA-256 **before modeling**; if the upstream version changes, it stops rather than silently mixing datasets.
- Raw CSV is not in Git. The loader downloads automatically when internet is available. If offline, download the exact CSV yourself to `data/raw/Telco-Customer-Churn.csv` and re-run the training command.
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
mini-production-ml-system/
  README.md, requirements.txt, .gitignore
  data/raw/                 # fetched IBM CSV, gitignored; synthetic demo locally only
  src/data_pipeline.py      # verified download, audit, stratified split
  src/train.py              # 3 pipelines, validation threshold, frozen test, artifacts
  src/evaluate.py           # PR, ROC, F1, costs, figures
  src/monitoring.py         # numeric PSI/KS; categorical TVD & unseen rate
  serving/schemas.py        # Pydantic input/output contracts
  serving/app.py            # GET /health, POST /predict
  serving/benchmark.py      # live sequential HTTP timings, CSV + JSON
  tests/                    # automated tests incl. startup failure and API behavior
  scripts/                  # synthetic fixture, diagrams, report builder
  artifacts/                # Joblib + model and schema JSON
  reports/metrics/          # actual outputs of local runs
  reports/figures/          # model, architecture, monitoring figures
  reports/report_source/    # editable narrative and rubric audit
```

## 5. Setup (Python 3.11+; tested on Linux Python 3.13.5)

From the repository root. **Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
python -m pytest -q
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

**macOS / Linux shell:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.train
python -m pytest -q
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

`python -m src.train` downloads the IBM CSV if not already present, checks its SHA-256, trains and creates the model and evaluation outputs. The shell commands above are **instructions, not verification that Windows or Python 3.11 were tested**; direct execution was performed in Linux with Python 3.13.5.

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

`POST /predict`: JSON object with **19 feature fields**; numeric `SeniorCitizen` (0/1), `tenure` (0..150), `MonthlyCharges` (0..10,000), optional/nullable `TotalCharges` (0..1,000,000), and 15 nonblank categorical fields. Unknown categories are accepted and transformed with `OneHotEncoder(handle_unknown='ignore')`, with production unseen-rate alerts. Extra fields or malformed payload return HTTP 422. Scoring failure returns 503, not a fake probability.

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

**Important after real IBM retraining:** restart the API process and **rerun the benchmark**, so the recorded `model_versions_seen` matches `artifacts/metadata.json` before generating a final PDF.

## 8. Drift prototype and incident playbook

![Monitoring diagram](reports/figures/monitoring_architecture.png)

Example, using the **synthetically altered** demo window against the current IBM training reference:

```bash
python -m src.monitoring --reference artifacts/drift_reference.json --csv data/fixtures/SYNTHETIC_DRIFT_ALTERED.csv --out reports/metrics/drift_synthetic_experiment.json --synthetic-demo
```

Reference bins and category proportions were fitted on **training data only**. Monitor PSI (frozen quantile binning with epsilon smoothing), two-sample KS, category Total Variation Distance, new-category rate, missingness, schema rejects; use stable nonempty windows (suggest >=100). Example triggers are PSI >= 0.20, KS >= 0.20, TVD >= 0.20, unseen >=5%, missingness +5 percentage points. They are **illustrative**, not empirically calibrated for real operations. Even a flagged distribution shift does not prove concept drift.

For actual operations: input/schema checks and error rates daily (API/ops owner); distribution metrics weekly (data owner); and *label-dependent* PR-AUC, recall, precision, calibration, retention outcomes after delayed outcomes arrive (ML/model owner). An alert starts source investigation and root-cause analysis; retrain only after label-quality checks and holdout comparisons. On artifact loss/failure, report 503 and queue requests externally rather than issuing fake decisions. Escalate sustained p95/p99 increases or 5xx bursts; label-free PSI cannot by itself validate model quality.

## 9. Report regeneration and submission gate

```bash
python -m scripts.create_diagrams
python -m scripts.build_report
```

This creates `reports/MLME_Technical_Report_DRAFT.pdf` with an explicit evidence-source label and draft submission warnings and an editable `reports/report_source/technical_report.md`.

Only when IBM data training, matching HTTP benchmarking, and public GitHub publication have been completed:

```bash
python -m scripts.build_report --final --student-name "Your Actual Full Name" --student-id "YOUR_REAL_ID" --repo "https://github.com/your-real-username/your-real-repository"
```

A final report is **blocked** if the trained artifact is synthetic, if the benchmark model version is different, or if name, ID or repository URL are missing. The resulting output follows `MLME_Assignment_<Student_ID>_<Full_Name>.pdf`. A final report needs manual public-link verification and personal review before LMS submission; we cannot publish to your GitHub account in an offline environment.

See `reports/report_source/rubric_checklist.md` for evidence references and remaining blockers.

## 10. Public GitHub publishing (after reviewing what will be uploaded)

Create a **new public** repository in your own GitHub account, without auto-generating a README. Inspect `git status` and verify no secrets, personal records, synthetic datasets mistaken for real experiments or private files are staged. From the project root:

```bash
git init
git add .
git status
git commit -m "Implement verified churn ML system"
git branch -M main
git remote add origin https://github.com/YOUR_ACTUAL_USERNAME/YOUR_ACTUAL_REPOSITORY.git
git push -u origin main
```

**The URL above is a command template, NOT a repository claim or final PDF link.** Set an actual public repo URL only after it exists. The raw IBM CSV and trained Joblib are excluded from Git; `python -m src.train` regenerates them. If you intend to ship model artifacts instead, review licensing, file provenance and trust boundaries first. Repository creation and authenticated pushing were not performed in this environment.

## 11. Known limitations and integrity

- Direct download was network-blocked in the authoring sandbox; the user supplied the canonical CSV and its checksum matched. IBM training and matching HTTP benchmarking were executed.
- All 31 automated regression and IBM artifact integration tests passed on Linux 3.13.5; Windows 3.11 is *not verified*.
- No company intervention-cost records, timestamps, prospective live traffic, protected-group audit or causal uplift measurements exist.
- Model selection and decision-threshold tuning share the validation partition; monitor overfitting/threshold stability with prospective data.
- Batch deployments, auth, rate limiting, TLS, production concurrency scaling, storage infrastructure and durable metric aggregation are not implemented in this local academic demo.
- Dataset data rights and operational policies must be reassessed before real customer data is used.

**Third-party credit:** IBM example data repository; NumPy, Pandas, Scikit-learn, SciPy, FastAPI, Pydantic, Joblib, HTTPX, Pytest, Matplotlib and ReportLab. See the applicable projects' licenses for their full terms.

## 12. Enhanced validation and operational evidence

The original frozen IBM model and test metrics are unchanged. Run `python -m scripts.extended_evaluation` after training to reproduce training-only category EDA and validation-only Recall@Precision, Brier score/reliability, AP bootstrap interval, permutation importance and hypothetical cost sensitivity. These diagnostics do not alter the model or threshold. Model checksum and split ID digests are checked before analysis.

While the API is running, execute `python -m serving.load_benchmark --url http://127.0.0.1:8000/predict`. Four closed-loop client configurations (1/5/10/20, 200 measured requests each, 12 warm-ups each) plus 120 repeated robustness requests are recorded in `reports/metrics/load_benchmark.json` and `load_benchmark_raw.csv`. Identical request payloads do not establish realistic capacity; throughput includes client setup. Request middleware emits JSON route, method, status, request ID and latency without payloads. This is local logging, not deployed observability. Use `python -m pytest -q --junitxml=reports/metrics/pytest_results.xml` to recreate test evidence. The CI workflow is configured for Python 3.13; remote execution must be checked after publication. Do not claim it has passed until verified.

**Rollback:** retain a versioned, trusted prior artifact directory; suspend promotion on sustained errors or latency degradation, restore the previous pipeline/metadata/schema/reference bundle atomically, restart, verify `/health` and compare a known smoke payload. Do not load untrusted serialized files. Revalidate score-time feature availability and calibration before production use.

When regenerating recorded results, run the sequential and concurrent benchmarks against the newly generated artifact and regenerate `python -m scripts.extended_evaluation`; do not mix artifact versions. `python -m scripts.build_report` regenerates the public draft; the personal final report is generated locally with `--final` and student details. The public repository intentionally excludes the personal final PDF and student ID.
