# Strict 20-mark rubric-to-evidence checklist

Status: verified IBM sample-data experiment; public repository and student details pending. Scores are conservative self-assessment, not instructor marks.

| Criterion | Evidence | Verification / remaining limitations | Provisional marks |
|---|---|---|---:|
| Problem & data | src/data_pipeline.py; docs/feature_rationale.md; data_audit.json; split_manifest.json; PDF sections 1–2 | Canonical SHA-256 matched, 7,043 records, 11 missing TotalCharges, no duplicate IDs, stratified disjoint partitions, train-only transformations. No reliable event dates or prospective validation. | 3.6/4 |
| Model & correctness | src/train.py; src/evaluate.py; evaluation.json; test_error_analysis.json; validation PR and confusion plots; PDF section 3 | Three models, class weighting, validation-only threshold. Random forest 0.28; held-out AP .6575, recall .9036, F1-macro .6616; cost 452 vs 777 best constant policy. Costs hypothetical, calibration not established; Recall@Precision not separately reported. | 3.5/4 |
| Serving & design | serving/app.py; schemas.py; artifact metadata; architecture figure; PDF section 4 | Health, validated predictions, fail-closed artifact handling, integration test against IBM artifact; local prototype without authentication or TLS. | 3.5/4 |
| Operations & drift | benchmark_raw.csv; benchmark_summary.json; monitoring.py; drift_synthetic_experiment.json; tests; PDF section 5 | 120 live HTTP requests, 0 failures; p50 9.64, p95 11.46, p99 12.86 ms; 28 tests passed; 10 synthetic-window alerts against IBM training reference. No concurrent or live-production traffic; alert thresholds illustrative. | 3.5/4 |
| Documentation | README.md; pinned requirements; editable source; eight-page PDF; section 6 | Public repository and student identity missing; draft is not submission-ready. | 1.0/4 |
| **Total** | quality_audit.json | **Provisional self-assessment only** | **15.1/20** |

## Remaining actions

1. Review and understand all code, cost assumptions and model limitations; verify locally on Windows if desired.
2. Publish source and reproducibility instructions in a public GitHub repository. Do not commit raw customer records or untrusted artifacts. Verify link while signed out.
3. Supply actual student name, student ID and public repository URL; regenerate with the README final command and verify clickable links on cover and section 6.
4. Submit the single consolidated PDF only, after reviewing academic-integrity requirements.

## Integrity notes

- The uploaded IBM CSV matched the previously pinned source digest. It is sample data, not independently verified real customer transactions.
- Training was repeated deterministically with unchanged model selection and threshold rules; no test-driven tuning occurred. The held-out partition is not used for selection. Tests use synthetic fixtures plus a separate actual-artifact integration test.
- Benchmark model version agrees with the deployed artifact. Local sequential timings are not production SLOs.
- The drift experiment uses an artificial window, not observed production data.
