"""Static and measured-evidence consistency audit; fail if technical integrity checks fail."""
import json,re,sys
from pathlib import Path
from pypdf import PdfReader
from src.data_pipeline import sha256_file,EXPECTED_SHA256
from src.data_pipeline import save_json
from scripts.build_report import parse_tests


def audit():
    base=Path('.')
    m=json.loads(Path('artifacts/metadata.json').read_text())
    e=json.loads(Path('reports/metrics/evaluation.json').read_text())
    b=json.loads(Path('reports/metrics/benchmark_summary.json').read_text())
    split=json.loads(Path('reports/metrics/split_manifest.json').read_text())
    tests=parse_tests(Path('reports/metrics/pytest_results.xml'))
    pdf=Path('reports/MLME_Technical_Report_DRAFT.pdf')
    req=Path('requirements.txt').read_text().splitlines()
    report_text=''.join(page.extract_text() or '' for page in PdfReader(pdf).pages)
    checks={
      'artifact_sha256_matches_metadata': sha256_file(Path('artifacts/pipeline.joblib'))==m['model_sha256'],
      'model_in_evaluation_matches_deployed': e['selection']['model']==m['selected_model'] and e['selection']['threshold']==m['decision_threshold'],
      'benchmarked_model_version_matches_deployed': b.get('model_versions_seen')==[m['model_version']],
      'at_least_100_live_HTTP_requests': b['total_requests']>=100 and b['successful_requests']+b['failed_requests']==b['total_requests'],
      'no_failed_benchmark_requests': b['failed_requests']==0,
      'latency_quantiles_ordered': b['latency_p50_ms']<=b['latency_p95_ms']<=b['latency_p99_ms'],
      'pytest_pass': tests['tests']>=17 and tests['errors']==0 and tests['failures']==0,
      'split_counts_match_meta': all(m[{'train':'training_rows','val':'validation_rows','test':'test_rows'}[n]]==v['rows'] for n,v in split.items()),
      'dependencies_are_pinned':all(re.fullmatch(r'[a-zA-Z][\w.-]*==[\w.]+',r) for r in req if r.strip()),
      'pdf_has_six_to_ten_pages':6<=len(PdfReader(pdf).pages)<=10,
      'pdf_has_no_false_IBM_metrics_claim': ('SYNTHETIC ENGINEERING DEMONSTRATION' in report_text if m['data_source']!='IBM Telco Customer Churn' else True),
      'sample_source_checksum_recognized':m['data_sha256']==EXPECTED_SHA256 if m['data_source']=='IBM Telco Customer Churn' else True,
      'required_tech_files_present':all(Path(p).exists() for p in ['README.md','src/train.py','src/data_pipeline.py','serving/app.py','serving/schemas.py','serving/benchmark.py','src/monitoring.py','reports/figures/system_architecture.png','reports/metrics/test_error_analysis.json']),
    }
    blockers=[]
    if m['data_source']!='IBM Telco Customer Churn':blockers.append('Actual IBM dataset not downloaded/trained/evaluated')
    if not (base/'.git').exists():blockers.append('Public GitHub repository not created/published')
    if 'Not supplied (draft only)' in report_text:blockers.append('Student name and ID missing')
    if 'PUBLIC GITHUB LINK NOT YET PROVIDED' in report_text:blockers.append('Public GitHub link missing from title and Section 6')
    result={'checks':checks,'passed':sum(checks.values()),'total':len(checks),
           'all_technical_checks_passed':all(checks.values()),
           'submission_ready':all(checks.values()) and not blockers,
           'blockers':blockers,
           'score':({'criterion_1':3.6,'criterion_2':3.5,'criterion_3':3.5,'criterion_4':3.5,'criterion_5':1.0,'total_provisional_out_of_20':15.1,'explanation':'Conservative readiness estimate; public repository and identity still missing. Not an instructor grade.'} if m['data_source']=='IBM Telco Customer Churn' else {'criterion_1':2.0,'criterion_2':2.0,'criterion_3':3.5,'criterion_4':3.0,'criterion_5':1.0,
                    'total_provisional_out_of_20':11.5,
                    'explanation':'Conservative self-audit for submitting this incomplete demo as-is; NOT an instructor grade. Technical readiness may improve substantially on verified IBM dataset and published GitHub.'}),
           'actual_test_count':tests['tests'],
           'benchmarked_request_count':b['total_requests'],
           'data_source':m['data_source']}
    save_json(Path('reports/metrics/quality_audit.json'),result)
    print(json.dumps(result,indent=2))
    if not all(checks.values()):sys.exit(1)

if __name__=='__main__':audit()
