# Rubric evidence matrix

The original IBM fitted model, threshold and held-out evaluation remain fixed. New CV and calibration experiments are train/validation-only challenger studies. All scores and costs are illustrative, not company financial data.

| Criterion | Evidence | Remaining limitation |
|---|---|---|
| Problem/data | `src/data_pipeline.py`, `data_audit.json`, `split_manifest.json`, `docs/feature_rationale.md`, `numeric_eda.png`, training category EDA | Cross-sectional data; future-cycle performance requires a dated prospective split. |
| Model | `evaluation.json`, `extended_evaluation.json`, `reviewer_diagnostics.json`, PR, confusion, reliability, importance and cost figures | Calibrated challengers not promoted; need a new prospective test. Original score is uncalibrated. |
| Serving | `artifacts/pipeline.joblib`, SHA-256 in metadata, FastAPI, schemas, component diagram, fallback and request tracing tests | Local prototype; no production auth/TLS or distributed artifact storage. |
| Operations | sequential and concurrent benchmark JSON/raw CSV, drift experiment, 34 tests, numeric retraining investigation thresholds, fallback and rollback | Paired 1/2-worker local profiling (`worker_profile.json`); causal contention hypothesis and live workload/SLO remain unvalidated. |
| Documentation | pinned dependencies, README, technical PDF/source, successful reviewed implementation CI run 47514794586 (67028e2), updated workflow | Later profiling revision CI requires independent verification. Personal PDF and ID excluded from Git. |
