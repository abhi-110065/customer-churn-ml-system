# Customer Churn Prediction - Technical Report Source

**Institution:** BITS Pilani WILP  
**Public repository:** https://github.com/abhi-110065/customer-churn-ml-system  
**Model version:** `churn-v1-16320c9c1e-6540a2b1`  
**Source:** `IBM Telco Customer Churn`

## Section 1. Executive Summary & Problem Formulation

Use recorded customer information to estimate $P(Churn=Yes\mid X=x)$ from 19 non-ID features. A binary action predicts churn for $p(x)\geq t$. On validation data, minimize an *illustrative* cost: $1\times FP + 5\times FN$. No customer retention financial data underlies these weights. **The IBM file has no suitable timestamps and does NOT establish future-cycle forecast performance.**

## Section 2. Dataset, EDA & Leakage Prevention

IBM sample source: https://github.com/IBM/telco-customer-churn-on-icp4d (archived; Apache-2.0 repository). CSV direct link documented in README. Expected SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. In this run the measured dataset was **IBM Telco Customer Churn**, 7043 records, 21 columns, 1869 positives (26.5%), 11 missing `TotalCharges`.

Stratified 70/15/15 train/validation/test: **4929 / 1057 / 1057**. `customerID` (identifier) and `Churn` (label) excluded from X. Preprocessing is fit on the training split only. `TotalCharges` may correlate with `tenure` without being logically leaked; serving-time availability must be validated externally. No temporal leakage claims are possible without timestamps.

## Section 3. Modeling & Evaluation

The baseline is class-prior DummyClassifier, then class-weighted LogisticRegression, then a balanced RandomForestClassifier. Each uses numeric median imputation and standardization plus categorical most-frequent imputation and unknown-safe one-hot encoding. Note: average precision (AP) differs from trapezoidal PR-AUC.

| Validation model | AP | ROC-AUC | Recall @0.50 | F1-macro @0.50 | Best t | Loss at best t |
|---|---:|---:|---:|---:|---:|---:|
| dummy_prior | 0.266 | 0.500 | 0.000 | 0.423 | 0.26 | 776.0 |
| logistic_regression | 0.624 | 0.829 | 0.769 | 0.710 | 0.33 | 472.0 |
| random_forest | 0.629 | 0.834 | 0.690 | 0.729 | 0.28 | 472.0 |

The model and threshold selected from validation-only loss are **random_forest** at **0.28**. Held-out test results (on the named evidence dataset): AP 0.658, ROC-AUC 0.849, precision 0.444, recall 0.904, F1 0.595, F1-macro 0.662, confusion [[460, 317], [27, 253]], total illustrative cost 452.0; always-churn / never-churn cost 777.0/1400.0. The cost difference vs the best constant action is -325.0 units (positive means worse). Do not optimize on this held-out test. Sample size and threshold-search optimism limit generalization. Figures: ../figures/validation_pr.png and ../figures/test_confusion.png.


### Extended validation diagnostics (no test reuse)

Recall@Precision, Brier score, reliability, permutation importance, train-only category EDA, bootstrap AP and cost sensitivity: `../metrics/extended_evaluation.json`. Figures: `../figures/eda_calibration.png`, `../figures/importance_cost.png`. These diagnostics do not alter the frozen model or threshold.

## Section 4. Production System Architecture & Serving

Architecture image: ../figures/system_architecture.png. The SHA-256 verified fitted pipeline is loaded once during FastAPI startup. `GET /health` responds ready with model version; `POST /predict` returns uncalibrated risk_score, decision, saved threshold, version and fallback flag. Invalid fields/ranges/malformed JSON -> HTTP 422; missing/corrupted artifact or scoring failure -> HTTP 503. Unknown categories follow OHE ignore policy while drift checks monitor their frequency. Default fail-closed; opt-in configured training prior is flagged as fallback, with null action and threshold. The exact artifact is included.

## Section 5. Benchmarking, Robustness & Monitoring

**Actual local HTTP requests to an API serving the IBM Telco Customer Churn model**, sequential, after warm-up. **120** measured, **120** successful, **0** failures. p50 **9.65 ms**, p95 **11.68 ms**, p99 **13.76 ms**, mean **9.95 ms**, throughput **100.52 req/s**. This is not a concurrent-load or production latency claim. Raw times are in `../metrics/benchmark_raw.csv`.

Automated Pytest: **34** cases, **0** failures and **0** errors. Tests cover source schema, splits, train-only transformation, artifact equivalence, endpoint validation, corruption, unknown categories, missing TotalCharges, and benchmark integration. All figures and numeric outputs must agree with stored metrics.

Frozen training-bin PSI (epsilon smoothing) and two-sample KS monitor numeric data, while category TVD and unseen-rate track categorical distributions. Example alerts: PSI >=0.20, KS>=0.20, TVD>=0.20, missingness +5pp, unseen categories >=5%. Synthetic alteration produced 10 alerts: tenure:PSI>=0.20, tenure:KS>=0.20, MonthlyCharges:PSI>=0.20, TotalCharges:PSI>=0.20, TotalCharges:KS>=0.20, Dependents:TVD>=0.20, PhoneService:TVD>=0.20, MultipleLines:TVD>=0.20, Contract:TVD>=0.20, Contract:unseen>=5%. **These are NOT real production observations or calibrated thresholds.** Track p95/p99, HTTP 422/5xx, throughput, resource consumption daily; track labeled AP, calibration and recall only after delayed labels become available. Retraining requires cause analysis and prospective evaluation.


### Additional measured operational evidence

Four local load configurations and six payload stress scenarios: `../metrics/load_benchmark.json` and `../metrics/load_benchmark_raw.csv`. Request ID and JSON logs are implemented without payload content. GitHub Actions passed for reviewed implementation 67028e2 (run 47514794586). Later profiling changes require a separate run.

## Section 6. Reproducibility, Repository & Conclusions

Run `python -m src.train`, `python -m pytest -q`, `python -m uvicorn serving.app:app`, `python -m serving.benchmark --requests 120 --warmup 12`, and `python -m scripts.build_report` after installing pinned `requirements.txt`. Full Windows/Unix commands are in README. See `rubric_checklist.md` for individual evidence files and outstanding requirements. The personal submission report is not stored in the public repository.

## Reviewer follow-up

Train-only CV grid search, sigmoid calibration, and validation threshold reoptimization: `../metrics/reviewer_diagnostics.json`. Both calibrated challengers tie at 475 vs frozen 472; retain tested forest and prefer LR for a prospective challenger. No test scoring or promotion. Training numeric class densities: `../figures/numeric_eda.png`. Retraining investigation: complete 30-day labelled cohort (n>=100, both classes) AP drop >0.05 below 0.6575, or two consecutive weekly PSI >=0.25 windows (n>=100); fresh holdout required. Paired one/two-worker resource measurements: `../metrics/worker_profile.json`; contention remains a causal hypothesis. At the next prospective-data checkpoint, compare calibrated LR in shadow mode and promote only after fresh labeled cost, calibration and reliability gates are met.
