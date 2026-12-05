# Enhanced rubric evidence matrix

All five criteria have evidence at Level 4; no grade is guaranteed. No test-set tuning or retraining was performed during the enhancement. The original IBM model checksum and test metrics are retained.

| Criterion | Evidence | Remaining limitation |
|---|---|---|
| Problem/data | `src/data_pipeline.py`, `data_audit.json`, `split_manifest.json`, `docs/feature_rationale.md`, training category EDA in `extended_evaluation.json` | Cross-sectional sample has no prospective timestamps; fairness review needed. |
| Model | `evaluation.json`, `extended_evaluation.json`, reliability/importance/cost figures, `tests/test_enhancements.py` | Validation diagnostics are exploratory; calibration and cost assumptions require prospective validation. |
| Serving | `serving/app.py`, `schemas.py`, architecture, request logging tests and README rollback | No auth/TLS or production monitoring deployment. |
| Operations | `benchmark_summary.json`, `load_benchmark.json`, raw CSVs, `drift_synthetic_experiment.json`, 31 tests | Local repeated payloads, no resource profiling or live SLO; CI remote run not yet verified. |
| Documentation | pinned requirements, README, report generator, public draft, source, CI configuration | Verify enhanced public commit and personal final PDF links before submission. |
