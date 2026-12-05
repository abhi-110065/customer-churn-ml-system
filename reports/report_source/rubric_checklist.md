# Rubric evidence matrix

The original IBM fitted model, threshold and held-out evaluation remain fixed. New CV and calibration experiments are train/validation-only challenger studies. All scores and costs are illustrative, not company financial data.

| Criterion | Evidence | Remaining limitation |
|---|---|---|
| Problem/data | `src/data_pipeline.py`, `data_audit.json`, `split_manifest.json`, `docs/feature_rationale.md`, training class density and category EDA | Cross-sectional data; future-cycle performance requires a dated prospective split. |
| Model | `evaluation.json`, `extended_evaluation.json`, `reviewer_diagnostics.json`, PR, confusion, reliability, importance and cost figures | Calibrated challengers not promoted; need a new prospective test. Original score is uncalibrated. |
| Serving | `artifacts/pipeline.joblib`, SHA-256 in metadata, FastAPI, schemas, component diagram, fallback and request tracing tests | Local prototype; no production auth/TLS or distributed artifact storage. |
| Operations | sequential and concurrent benchmark JSON/raw CSV, drift experiment, 34 tests, numeric retraining investigation thresholds, fallback and rollback | Hypothesized contention not resource-profiled; no live workload/SLO or multi-worker scaling study. |
| Documentation | pinned dependencies, README, technical PDF/source, successful earlier CI run 47511523426, updated workflow | New revision CI independently verified only after publication. Personal PDF and ID excluded from Git. |
