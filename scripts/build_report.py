"""PDF + editable narrative, deriving every numeric result from executed artifacts.
Final mode refuses synthetic or benchmark/model mismatch and missing submission details.
"""
from __future__ import annotations
import argparse, json, re, html
from pathlib import Path
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether)
from src.data_pipeline import EXPECTED_SHA256

NAVY=colors.HexColor('#1c3147')
TEAL=colors.HexColor('#126a78')
GRAY=colors.HexColor('#566a7a')
LIGHT=colors.HexColor('#edf3f7')
RED=colors.HexColor('#993b31')
PAGE_W,PAGE_H=A4


def S():
    return {
      'title':ParagraphStyle('TitleCustom',fontName='Helvetica-Bold',fontSize=25,leading=30,textColor=NAVY,spaceAfter=16),
      'subtitle':ParagraphStyle('SubtitleCustom',fontName='Helvetica',fontSize=13,leading=19,textColor=TEAL,spaceAfter=14),
      'h1':ParagraphStyle('H1Custom',fontName='Helvetica-Bold',fontSize=15,leading=20,textColor=NAVY,spaceBefore=4,spaceAfter=10),
      'h2':ParagraphStyle('H2Custom',fontName='Helvetica-Bold',fontSize=10.3,leading=14,textColor=TEAL,spaceBefore=9,spaceAfter=5),
      'body':ParagraphStyle('BodyCustom',fontName='Helvetica',fontSize=9.1,leading=13.3,textColor=NAVY,spaceAfter=7),
      'small':ParagraphStyle('SmallCustom',fontName='Helvetica',fontSize=7.8,leading=10.8,textColor=NAVY,spaceAfter=5),
      'caption':ParagraphStyle('CaptionCustom',fontName='Helvetica-Oblique',fontSize=7.8,leading=11,textColor=GRAY,spaceAfter=9),
      'flag':ParagraphStyle('FlagCustom',fontName='Helvetica-Bold',fontSize=10,leading=15,textColor=RED,spaceAfter=10),
      'th':ParagraphStyle('THCustom',fontName='Helvetica-Bold',fontSize=8,leading=11,textColor=colors.white),
      'tc':ParagraphStyle('TCCustom',fontName='Helvetica',fontSize=8,leading=10.8,textColor=NAVY),
    }


def fmt(x,n=3):return f'{x:.{n}f}'

def P(st,text,style='body'):
    return Paragraph(text,st[style])

def tbl(st,head,rows,widths=None):
    data=[[P(st,html.escape(str(v)),'th') for v in head]]
    data.extend([[P(st,html.escape(str(v)),'tc') for v in row] for row in rows])
    t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([
       ('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'TOP'),
       ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT]),
       ('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#c4d5de')),
       ('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),
       ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
    ]));return t


def page(canvas,doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#c7d8df'))
    canvas.line(42,PAGE_H-37,PAGE_W-42,PAGE_H-37)
    canvas.setFont('Helvetica',8)
    canvas.setFillColor(TEAL)
    canvas.drawString(42,PAGE_H-28,'BITS PILANI WILP  /  ML MODEL ENGINEERING')
    canvas.setFillColor(GRAY)
    canvas.drawString(42,27,'ENGINEERING VALIDATION DRAFT' if getattr(doc,'is_draft',True) else 'TECHNICAL ASSIGNMENT REPORT')
    canvas.drawRightString(PAGE_W-42,27,f'{doc.page}')
    canvas.restoreState()


def img(path, width, maxheight=225):
    from PIL import Image as PILImage
    with PILImage.open(path) as im:w,h=im.size
    f=min(width/w,maxheight/h)
    return Image(str(path),width=w*f,height=h*f)


def parse_tests(path):
    import xml.etree.ElementTree as ET
    if not path.exists():return {'tests':'not measured','failures':'unknown','errors':'unknown'}
    root=ET.parse(path).getroot()
    suite=root if root.tag=='testsuite' else root.find('testsuite')
    return {k:int(suite.attrib.get(k,0)) for k in ['tests','failures','errors','skipped']}


def report_content(st,meta,evaluation,audit,split,benchmark,drift,tests,repo,person,id_,draft):
    story=[]
    h=lambda title:story.append(P(st,title,'h1'))
    sub=lambda title:story.append(P(st,title,'h2'))
    body=lambda title:story.append(P(st,title))
    small=lambda title:story.append(P(st,title,'small'))
    cap=lambda title:story.append(P(st,title,'caption'))
    flag=lambda title:story.append(P(st,title,'flag'))
    image_dir=Path('reports/figures')
    is_synthetic=meta['data_source']!='IBM Telco Customer Churn'
    marker='SYNTHETIC ENGINEERING DEMONSTRATION - NOT IBM MODEL RESULTS' if is_synthetic else 'VERIFIED IBM SAMPLE DATA EXECUTION'
    selected=evaluation['selection']['model'];threshold=evaluation['selection']['threshold']
    tm=evaluation['heldout_test_metrics']
    version=meta['model_version']

    # 1 / COVER
    story.extend([Spacer(1,55),P(st,'Design &amp; Build a Mini Production ML System','subtitle'),
        P(st,'Customer Churn Prediction','title'),
        P(st,'A cost-aware, leak-free, API-served machine-learning workflow','subtitle'),Spacer(1,20)])
    flag('DRAFT - NOT FOR LMS SUBMISSION' if draft else 'VERIFIED RUN - REVIEW BEFORE SUBMISSION')
    story.append(tbl(st,['IDENTITY / REQUIREMENT','RECORDED VALUE'],[
        ['Course','MSc ML Model Engineering | BITS Pilani WILP'],
        ['Assignment','Graded Assignment-1 | 20 marks'],
        ['Student name',person or 'Not supplied (draft only)'],
        ['Student ID',id_ or 'Not supplied (draft only)'],
        ['Build date',datetime.now().strftime('%d %B %Y')],
        ['Evidence dataset',meta['data_source']],
        ['Model version',version]],widths=[180,310]))
    story.append(Spacer(1,22))
    if repo:
        safe=html.escape(repo,quote=True)
        body(f'<b>PUBLIC CODE REPOSITORY:</b> <link href="{safe}" color="#126a78">{html.escape(repo)}</link>')
    else: flag('PUBLIC GITHUB LINK NOT YET PROVIDED - MANDATORY BEFORE SUBMISSION')
    body('This is an evidence-driven engineering report. Offline model evaluation, API behavior, '
         'latency, and monitoring signals are reported only for environments in which they were actually executed.')
    cap('IBM sample source: github.com/IBM/telco-customer-churn-on-icp4d (public repository, Apache-2.0).')
    story.append(PageBreak())

    # 2 / EXEC
    h('1  |  Executive summary & problem formulation')
    flag(marker)
    body('The objective is to identify subscribers likely to churn from billing, tenure, subscription and service attributes. '
         'A retention team could prioritize reviews of high-risk accounts, subject to operational budgets and ethical safeguards. '
         'This proof of concept provides local HTTP scoring and reproducible experimentation, not a live telco deployment.')
    sub('Key findings and engineering decisions')
    body(f"The selected {selected.replace('_',' ')} (t={threshold:.2f}) achieves held-out AP {tm['average_precision']:.3f}, ROC-AUC {tm['roc_auc']:.3f} and recall {tm['recall']:.1%}. Its illustrative test cost is {tm['cost_units']:.0f} units versus {min(tm['always_churn_cost_units'],tm['never_churn_cost_units']):.0f} for the best constant-action policy. The high-recall operating point trades precision for fewer missed churn cases. The serialized model and threshold remain fixed throughout all follow-up diagnostics.")
    sub('Mathematical objective')
    body('For an input vector x of 19 observed customer features, estimate <b>p(x) = P(Y = 1 | X = x)</b>, '
         'where Y=1 denotes the dataset label Churn=Yes. The binary action is <b>predict churn if p(x) is at least t</b>. '
         'The cost scenario on validation data chooses t to minimize <b>C(t) = 1 x FP(t) + 5 x FN(t)</b>. '
         'The 1:5 ratio represents hypothetical relative loss units, not company money.')
    sub('Input, output & operational paradigm')
    story.append(tbl(st,['Component','Definition'],[
       ['Target','Churn (Yes=1; No=0), as recorded in the sample dataset'],
       ['Numeric features','SeniorCitizen, tenure, MonthlyCharges, TotalCharges'],
       ['Categorical features','15 service, plan, demographic and payment attributes'],
       ['Excluded variables','customerID (identifier) and Churn (target)'],
       ['Serving mode','Stateless online single-record FastAPI endpoint; fixed saved model'],
       ['Response','Probability, selected binary decision, threshold and model version']],widths=[135,355]))
    sub('Prediction horizon: an important limitation')
    body('The IBM sample has no reliable event timestamp or feature-availability snapshots. Its Churn label '
         'supports retrospective classification, not a validated prediction of cancellation in the next billing cycle. '
         'A real forecasting claim would require dated observations and a prospective time-cutoff evaluation.')
    story.append(PageBreak())

    # 3 / DATA
    h('2  |  Dataset, EDA & leakage controls')
    flag(marker)
    body('The intended reference is the IBM Telco sample CSV hosted in its archived public repository. '
         'The loader checks a documented SHA-256 and an exact 21-column schema. During this run, ' +
         ('external CSV acquisition was blocked; the development fixture is a locally generated synthetic dataset. ' if is_synthetic else 'the locally supplied IBM CSV matched the expected SHA-256 exactly. ') +
         'The two sources are never mixed.')
    story.append(tbl(st,['Observed in this run','Value'],[
        ['Dataset identity',meta['data_source']],
        ['Rows / original columns',f"{audit['rows']:,} / {audit['columns_in_raw']}"],
        ['Positive examples',f"{audit['positive_count']:,} ({audit['positive_prevalence']*100:.1f}%)"],
        ['Blank / missing TotalCharges',str(audit['missing_by_feature']['TotalCharges'])],
        ['Duplicate customerIDs',str(audit['customer_id_duplicates'])],
        ['Train / validation / test',f"{split['train']['rows']} / {split['val']['rows']} / {split['test']['rows']}"],
        ['Validation positive share',f"{split['val']['prevalence']*100:.1f}%"],
        ['Test positive share',f"{split['test']['prevalence']*100:.1f}%"]],widths=[225,265]))
    sub('Data and leakage audit')
    body('A fixed-seed, two-stage stratified split produces 70/15/15 partitions with disjoint customer indices. '
         'Each SimpleImputer, StandardScaler and OneHotEncoder is fit within the training-only pipeline. '
         'Validation data selects models and thresholds; test labels are held out until the configuration is frozen. '
         'TotalCharges blanks become missing numeric values and are imputed. No time fields are fabricated.')
    body('TotalCharges correlates with tenure, but correlation with churn is not itself target leakage. '
         'The deployment team must verify that current contract and accumulated charge values exist at score time. '
         'Identifying variables are retained only for external tracking, not model inputs. '
         'Gender and age-proxy attributes require a fairness and governance review before live use.')
    sub('Feature availability and audit decisions')
    story.append(tbl(st,['Feature group','Decision and residual risk'],[
      ['Identifier and target','Exclude customerID and Churn; disjoint customer splits.'],
      ['Contract and tenure','Retain recorded values; future status changes would leak.'],
      ['Monthly/total charges','Use only charges available before scoring; blanks imputed on training.'],
      ['Service and payment fields','Use coarse categories; do not use post-cancellation updates.'],
      ['Demographics','Retain sample attributes for this experiment; fairness review before deployment.']],widths=[150,340]))
    small('The full 19-feature rationale and operational snapshot requirements are in docs/feature_rationale.md.')
    sub('Reproducible data contract')
    small(f"Canonical expected source SHA-256: {EXPECTED_SHA256}")
    small('Provenance and detailed missingness: reports/metrics/data_audit.json. Partition sizes and ID set digests: reports/metrics/split_manifest.json.')
    story.append(PageBreak())

    # 4 / MODEL
    h('3  |  Model development & evaluation')
    flag(marker)
    body('Every model uses the same train-only ColumnTransformer preprocessing. The benchmarks are '
         'a class-prior dummy model, a class-weighted logistic regression, and a balanced-subsample random forest '
         '(150 trees, minimum leaf=4, max depth=12, random seed=42).')
    rows=[]
    for name,m in evaluation['validation_metrics_at_0_5'].items():
        rows.append([name,fmt(m['average_precision']),fmt(m['roc_auc']),fmt(m['recall']),fmt(m['f1_macro']),
                    fmt(m['validation_best_threshold']['threshold'],2),fmt(m['validation_best_threshold']['total_cost_units'],1)])
    story.append(tbl(st,['Validation model','AP','ROC-AUC','Recall','F1-macro','Best t','Cost'],rows,[135,48,57,48,60,55,57]))
    cap('AP and ROC-AUC are threshold-independent; recall and F1-macro use t=0.50. Best t and cost use validation-only optimization (FP=1, FN=5). AP is average precision, not trapezoidal PR area.')
    body(f"<b>Frozen selection:</b> {selected.replace('_',' ')} at threshold <b>{threshold:.2f}</b>, chosen solely on validation cost; "
         'ties break by average precision. The selected model is not retrained between final evaluation and serialization.')
    story.append(tbl(st,['Held-out test metric','Recorded result'],[
        ['Average Precision (PR-AUC)',fmt(tm['average_precision'])],
        ['ROC-AUC',fmt(tm['roc_auc'])],['Precision / Recall',f"{fmt(tm['precision'])} / {fmt(tm['recall'])}"],
        ['F1 / F1 macro',f"{fmt(tm['f1'])} / {fmt(tm['f1_macro'])}"],
        ['Confusion matrix TN, FP / FN, TP',str(tm['confusion_matrix'])],
        ['Sample support (non-churn / churn)',f"{tm['support']['negative']} / {tm['support']['positive']}"],
        ['Selected / always-churn / never-churn cost',f"{fmt(tm['cost_units'],1)} / {fmt(tm['always_churn_cost_units'],1)} / {fmt(tm['never_churn_cost_units'],1)}"]],widths=[275,215]))
    if tm['delta_vs_best_constant_cost_units']>0:
        body('The chosen validation threshold <b>underperforms the best constant-action cost baseline on this held-out test</b>. This is a negative generalization result, not evidence of business savings. The test set must not be used to tune the threshold again.')
    else:
        body(f"The selected action reduces illustrative cost by {-tm['delta_vs_best_constant_cost_units']:.0f} units versus the best constant action. This is not measured retention revenue. Low precision means many outreach alerts will be unnecessary.")
    sub('Diagnostic figures')
    figs=Table([[img(image_dir/'validation_pr.png',233,maxheight=160),img(image_dir/'test_confusion.png',223,maxheight=160)]],colWidths=[244,246])
    story.append(figs)
    cap('Both visualizations are from the labeled data source shown above. They are not evidence of IBM predictive accuracy if the current report is a demo.')
    story.append(PageBreak())

    # Additional model diagnostics: validation only, frozen model.
    extension=Path('reports/metrics/extended_evaluation.json')
    if extension.exists() and not is_synthetic:
        x=json.loads(extension.read_text()); assert x['model_sha256']==meta['model_sha256']
        h('3  |  Extended model diagnostics (continued)')
        body('No test predictions were recomputed. Training-only EDA and the existing validation partition support the following descriptive analyses. The original model and threshold remain frozen; these exploratory alternatives are not new deployment decisions.')
        story.append(img(image_dir/'eda_calibration.png',488,maxheight=183))
        cal=x['calibration']; ci=x['validation_ap_bootstrap_95_percentile_ci']; v=x['validation_fixed_threshold']
        body(f"Validation Brier score {cal['brier_score']:.3f} vs constant training-prior {cal['constant_train_prior_brier']:.3f} (lower is better). The reliability curve indicates overconfidence, especially in intermediate bins. Validation AP {v['average_precision']:.3f}; conditional bootstrap 95% interval [{ci[0]:.3f}, {ci[1]:.3f}] (500 resamples; does not account for model selection).")
        story.append(tbl(st,['Minimum precision','Achieved precision','Maximum recall','Score cutoff'],[[f"{z['minimum_precision']:.0%}",f"{z['precision']:.2%}" if z['precision'] is not None else 'N/A',f"{z['recall']:.2%}" if z['recall'] is not None else 'N/A',f"{z['threshold']:.3f}" if z['threshold'] is not None else 'N/A'] for z in x['recall_at_precision']],[124,122,122,122]))
        cap('Recall@Precision is the best recall among nonempty validation operating points satisfying the precision floor; not a test-set guarantee.')
        story.append(img(image_dir/'importance_cost.png',488,maxheight=185))
        body('Contract, tenure and InternetService have the largest validation AP decreases after shuffling (five repeats). Correlated features can dilute importance; this is not causality. With equal costs, the frozen threshold underperforms the best constant policy on validation. Reassess costs before any threshold change.')
        story.append(PageBreak())

    # 5 / SERVING
    h('4  |  Production-style architecture & inference')
    story.append(img(image_dir/'system_architecture.png',width=488,maxheight=175))
    cap('Actual code architecture: verified inputs -> train-only pipeline -> frozen artifacts -> service -> tests/monitoring.')
    body('Model artifacts include pipeline.joblib, input_schema.json, metadata.json, drift_reference.json, '
         'evaluation.json and split_manifest.json. The metadata stores the file digest, training environment, '
         'model name, assumed cost ratio, threshold and source provenance. The API initializes once, validates '
         'the feature contract and artifact SHA-256, and loads a trusted fitted Joblib pipeline.')
    story.append(tbl(st,['HTTP contract','Behavior'],[
      ['GET /health','200 JSON: ready/model_ready/version; 503 if missing or corrupted artifact'],
      ['POST /predict','Validated 19-feature JSON; 200 probability, boolean churn decision, threshold, version'],
      ['HTTP 422','Missing required features, malformed JSON, invalid types/ranges, unexpected fields'],
      ['HTTP 503','Unavailable artifact, checksum/contract failure or internal scoring error'],
      ['Unknown category','Accepted by OHE with handle_unknown=ignore; separately monitored as drift'],
      ['TotalCharges missing','Allowed, represented as null and imputed by the saved pipeline']],widths=[132,358]))
    sub('Error policy & safety')
    body('The service never substitutes a fake normal-looking successful prediction when scoring fails. '
         'It logs internal exceptions server-side and returns a generic 503. Request middleware generates a unique X-Request-ID and logs status, route and latency as JSON without customer payloads. Retries and fallback queues would be '
         'implemented at the upstream application boundary. Model files are trusted local binaries only; '
         'untrusted Joblib files must never be deserialized. Authentication, rate limiting, durable logging and TLS '
         'are outside the scope of this local academic prototype.')
    story.append(PageBreak())

    # 6 / PERF
    h('5  |  Profiling, robustness & operational evidence')
    flag('BENCHMARK RUN THROUGH A REAL HTTP SERVER WITH A SYNTHETIC-DEMO MODEL' if is_synthetic else 'BENCHMARK RUN THROUGH A REAL HTTP SERVER WITH THE SELECTED IBM MODEL')
    body('The HTTPX benchmark uses time.perf_counter_ns, warm-up requests excluded from metrics, '
         'a representative valid JSON payload, and sequential client calls on loopback. It measures end-to-end '
         'request latency including JSON, web serving and model scoring. It is not concurrent-load testing or a production SLO.')
    story.append(tbl(st,['Measurement','Observed result','Measurement','Observed result'],[
      ['Measured requests',str(benchmark['total_requests']),'Warm-up requests',str(benchmark['warmup_requests'])],
      ['HTTP success / failures',f"{benchmark['successful_requests']} / {benchmark['failed_requests']}",'Wall duration',f"{fmt(benchmark['benchmark_duration_seconds'],2)} s"],
      ['p50 latency',f"{fmt(benchmark['latency_p50_ms'],2)} ms",'p95 latency',f"{fmt(benchmark['latency_p95_ms'],2)} ms"],
      ['p99 latency',f"{fmt(benchmark['latency_p99_ms'],2)} ms",'Mean latency',f"{fmt(benchmark['latency_mean_ms'],2)} ms"],
      ['Throughput',f"{fmt(benchmark['requests_per_second'],2)} req/s",'Clock','monotonic, ns precision'],
    ],widths=[116,129,116,129]))
    small(f"Environment: {html.escape(benchmark['platform'])} | Python {benchmark['python']} | HTTPX {benchmark['packages']['httpx']}")
    sub('Verified robustness')
    body(f"Pytest recorded <b>{tests['tests']} test cases, {tests['failures']} failures, {tests['errors']} errors</b>. "
         'Coverage includes schema integrity, split disjointness and stratification, train-only scaler fit, '
         'fitted model serialization, direct/API consistency, deterministic scores, probability limits, '
         'saved threshold use, malformed JSON, missing fields, incorrect numeric values, extreme outliers, '
         'unknown categories, optional TotalCharges and missing/corrupted artifacts.')
    body('The regression suite uses isolated synthetic fixtures; an additional integration test verifies the actual IBM artifact when available.')
    sub('Remaining operational limits')
    body('Sequential measurements use a local single-client transport; the next page adds concurrent loopback measurements. Neither experiment represents live traffic or network hops. Before external use, vary payloads and collect CPU, memory and calibrated SLO violations under realistic traffic.')
    cap('Raw per-request timing: reports/metrics/benchmark_raw.csv. Summary: benchmark_summary.json. Test evidence: pytest_results.xml.')
    story.append(PageBreak())

    # Additional load and robustness evidence.
    load_path=Path('reports/metrics/load_benchmark.json')
    if load_path.exists() and not is_synthetic:
        l=json.loads(load_path.read_text()); configs=l['configurations']; stress=l['stress']
        assert all(c['model_versions_seen']==[version] for c in configs)
        h('5  |  Concurrent-load & edge-case experiments (continued)')
        body('Four closed-loop HTTP experiments use independent persistent clients against a single local server, with 12 warm-ups per configuration and 200 measured requests. Throughput uses total wall time including client setup; latency includes request/response but not client construction.')
        story.append(tbl(st,['Clients','Success / total','p50 ms','p95 ms','p99 ms','Success/s'],[[c['clients'],f"{c['success']}/{c['requests']}",f"{c['p50_ms']:.2f}",f"{c['p95_ms']:.2f}",f"{c['p99_ms']:.2f}",f"{c['successful_rps']:.2f}"] for c in configs],[65,105,80,80,80,80]))
        body(f"At 20 clients, p95 rises to {configs[-1]['p95_ms']:.2f} ms from {configs[0]['p95_ms']:.2f} ms at one client, while throughput fails to improve. This suggests local contention/saturation, not proven CPU causality. Zero failures alone does not establish capacity. Investigate profiling, bounded queues and worker scaling before setting any production SLO.")
        sub('Live HTTP robustness experiment')
        story.append(tbl(st,['Payload scenario','Expected HTTP','Matching / total','Mean score'],[[z['scenario'].replace('_',' '),z['expected_status'],f"{z['matching_status']}/{z['requests']}",f"{z['mean_score']:.3f}" if z['mean_score'] is not None else 'Not scored'] for z in stress],[195,95,110,90]))
        body('Missing optional charges and unseen plan codes are accepted, while missing tenure and out-of-contract numeric values fail validation. Upper-bound inputs are contract-valid but out of training distribution: a response is not evidence of prediction reliability. Repeated identical inputs test deterministic behavior, not population robustness.')
        sub('Operational controls and rollback')
        body('Correlate requests with X-Request-ID and JSON status/latency logs; aggregate without customer payloads. Keep versioned, checksum-verified previous artifacts; if a release causes sustained errors or latency breaches, stop promotion, restore the previous verified artifact bundle, restart, check /health and score a known smoke payload. CI workflow runs training, tests and validation diagnostics on GitHub Actions; remote execution has not yet been verified.')
        cap('Evidence: load_benchmark.json, load_benchmark_raw.csv and pytest_results.xml. No production cluster, workload mix, resource profiling or externally validated SLO is claimed.')
        story.append(PageBreak())

    # 7 / MONITOR
    h('5  |  Monitoring & drift response (continued)')
    story.append(img(image_dir/'monitoring_architecture.png',width=485,maxheight=145))
    cap('Proposed monitoring workflow (not evidence of a deployed monitoring service).')
    body('Training-only feature reference distributions support periodic unlabelled checks. Numeric PSI '
         'uses frozen quantile boundaries with epsilon smoothing; a two-sample KS statistic checks continuous '
         'features. Categorical TVD, unseen-category frequency and missingness are monitored separately. '
         'Changes may reflect seasonal or ingestion shifts, not necessarily concept drift.')
    story.append(tbl(st,['Layer','Example trigger (not validated)','First response / owner'],[
      ['Data','PSI >= 0.20 or KS >= 0.20; n >= 100','Review upstream mapping & data source / Data Eng'],
      ['Category','TVD >= 0.20; unseen values >= 5%','Audit new contract codes / Data Eng'],
      ['Input quality','Missingness +5 percentage points; 422 spike','Inspect field mapping / API Ops'],
      ['System','p95/p99 rise vs local baseline; 5xx > 1%','Inspect CPU, model load and errors / Ops'],
      ['Prediction','Probability quantiles/positive rate shift','Check data and label delay / ML owner'],
      ['Concept/performance','Labeled PR-AUC, recall, precision degrade','Assess delayed outcomes / ML owner']],widths=[92,197,201]))
    sub('Synthetic alteration experiment')
    body(f"An intentionally altered <b>synthetic</b> 250-row batch generated <b>{len(drift['alerts'])} feature alerts</b>, "
         f"including {', '.join(html.escape(a) for a in drift['alerts'][:4])}. "
         'This verifies the prototype alarm path; it is NOT a production drift observation.')
    sub('Label-dependent monitoring & retraining gate')
    body('Evaluate precision, recall, AP and calibration only after churn outcomes arrive and a label-availability '
         'window is complete; compare retained cohorts with a versioned reference. A distribution alarm alone should '
         'not automatically retrain. Any proposed retraining first needs label-quality review, validation and a fresh '
         'prospective test, then rollback readiness. Example thresholds must be calibrated using real operational data.')
    story.append(PageBreak())

    # 8 / REPRO
    h('6  |  Reproducibility, repository & conclusions')
    flag(('DRAFT BLOCKER: IBM RUN + REBENCHMARK + PUBLIC LINK REQUIRED' if is_synthetic else ('DRAFT: PERSONAL SUBMISSION DETAILS REQUIRED' if repo else 'DRAFT BLOCKER: PUBLIC REPOSITORY LINK AND STUDENT DETAILS REQUIRED')) if draft else 'REVIEW PUBLIC LINK AND REPORT CONTENT BEFORE LMS SUBMISSION')
    if repo:
        escaped=html.escape(repo,quote=True)
        body(f'<b>Public GitHub repository:</b> <link href="{escaped}" color="#126a78">{escaped}</link>')
    else:
        body('<b>Repository publication:</b> Not yet completed. A real, publicly accessible GitHub link '
             'must appear here and on the title page before final submission.')
    sub('Reproduction commands (run from repository root)')
    body('1. Create Python venv; install <b>pip install -r requirements.txt</b>. '
         '2. Fetch/verify IBM data and train with <b>python -m src.train</b>. '
         '3. Run <b>python -m pytest -q</b>. '
         '4. Start <b>python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000</b>. '
         '5. Run <b>python -m serving.benchmark --requests 120 --warmup 12</b>. '
         '6. Run <b>python -m scripts.extended_evaluation</b> and <b>python -m serving.load_benchmark</b> (API running). 7. Regenerate report per README. '
         'Windows PowerShell and Unix command variants are included in README.md.')
    sub('Rubric readiness audit')
    story.append(tbl(st,['4-mark criterion','Verifiable evidence','Remaining deployment limitation'],[
      ['1. Problem & Data','data_audit.json; split_manifest.json; test_data.py','Run canonical IBM dataset' if is_synthetic else 'Prospective time-based validation'],
      ['2. Model & Metrics','evaluation.json; PR and confusion plots; test_model.py','Real test-set metrics, error analysis' if is_synthetic else 'Prospective calibration and cost validation'],
      ['3. Serving & Design','serving/; diagrams; test_api.py','Review operating assumptions'],
      ['4. Operations & Drift','benchmark_raw.csv; monitoring JSON; tests','Benchmark real model; live SLO calibration' if is_synthetic else 'Live SLO and workload validation'],
      ['5. Presentation','README.md; report source/PDF; requirements.txt','Verify public link; personal review']],widths=[115,204,171]))
    sub('Conclusions')
    body('The engineering pipeline, artifact handling, FastAPI service, validation tests, latency harness and '
         'drift prototype have been demonstrated locally. ' + ('The current evidence is limited to deliberately synthetic training data. Retrain and rebenchmark on verified IBM data. ' if is_synthetic else 'The model and HTTP benchmark use the verified IBM sample dataset. Cross-sectional results do not establish prospective performance. ') + 'Review the repository and student details before submission.')
    small('Data attribution: IBM telco-customer-churn-on-icp4d; license indication on official repo: Apache-2.0. '
          'Implementation libraries: NumPy, Pandas, SciPy, Scikit-learn, FastAPI, Pydantic, Joblib, HTTPX, Pytest, Matplotlib, ReportLab.')
    return story


def build_markdown(meta,ev,audit,split,bench,drift,tests,repo,person,id_,draft,path):
    tr=ev['heldout_test_metrics'];s=ev['selection'];rows=[]
    for name,m in ev['validation_metrics_at_0_5'].items():
        rows.append(f"| {name} | {m['average_precision']:.3f} | {m['roc_auc']:.3f} | {m['recall']:.3f} | {m['f1_macro']:.3f} | {m['validation_best_threshold']['threshold']:.2f} | {m['validation_best_threshold']['total_cost_units']:.1f} |")
    txt=f'''# Customer Churn Prediction - Technical Report Source

**Status:** {('DRAFT: SYNTHETIC ENGINEERING DEMO' if meta['data_source']!='IBM Telco Customer Churn' else 'DRAFT: VERIFIED IBM RUN') if draft else 'REAL IBM RUN; verify all details before submission.'}
**Institution:** BITS Pilani WILP  
**Student:** {person or 'NOT PROVIDED'} | **Student ID:** {id_ or 'NOT PROVIDED'}  
**Public repository:** {repo or 'NOT PUBLISHED - MANDATORY'}  
**Model version:** `{meta['model_version']}`  
**Source:** `{meta['data_source']}`

## Section 1. Executive Summary & Problem Formulation

Use recorded customer information to estimate $P(Churn=Yes\\mid X=x)$ from 19 non-ID features. A binary action predicts churn for $p(x)\\geq t$. On validation data, minimize an *illustrative* cost: $1\\times FP + 5\\times FN$. No customer retention financial data underlies these weights. **The IBM file has no suitable timestamps and does NOT establish future-cycle forecast performance.**

## Section 2. Dataset, EDA & Leakage Prevention

IBM sample source: https://github.com/IBM/telco-customer-churn-on-icp4d (archived; Apache-2.0 repository). CSV direct link documented in README. Expected SHA-256 `{EXPECTED_SHA256}`. In this run the measured dataset was **{meta['data_source']}**, {audit['rows']} records, {audit['columns_in_raw']} columns, {audit['positive_count']} positives ({audit['positive_prevalence']:.1%}), {audit['missing_by_feature']['TotalCharges']} missing `TotalCharges`.

Stratified 70/15/15 train/validation/test: **{split['train']['rows']} / {split['val']['rows']} / {split['test']['rows']}**. `customerID` (identifier) and `Churn` (label) excluded from X. Preprocessing is fit on the training split only. `TotalCharges` may correlate with `tenure` without being logically leaked; serving-time availability must be validated externally. No temporal leakage claims are possible without timestamps.

## Section 3. Modeling & Evaluation

The baseline is class-prior DummyClassifier, then class-weighted LogisticRegression, then a balanced RandomForestClassifier. Each uses numeric median imputation and standardization plus categorical most-frequent imputation and unknown-safe one-hot encoding. Note: average precision (AP) differs from trapezoidal PR-AUC.

| Validation model | AP | ROC-AUC | Recall | F1-macro | Best t | Loss units |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The model and threshold selected from validation-only loss are **{s['model']}** at **{s['threshold']:.2f}**. Held-out test results (on the named evidence dataset): AP {tr['average_precision']:.3f}, ROC-AUC {tr['roc_auc']:.3f}, precision {tr['precision']:.3f}, recall {tr['recall']:.3f}, F1 {tr['f1']:.3f}, F1-macro {tr['f1_macro']:.3f}, confusion {tr['confusion_matrix']}, total illustrative cost {tr['cost_units']:.1f}; always-churn / never-churn cost {tr['always_churn_cost_units']:.1f}/{tr['never_churn_cost_units']:.1f}. The cost difference vs the best constant action is {tr['delta_vs_best_constant_cost_units']:.1f} units (positive means worse). Do not optimize on this held-out test. Sample size and threshold-search optimism limit generalization. Figures: ../figures/validation_pr.png and ../figures/test_confusion.png.

## Section 4. Production System Architecture & Serving

Architecture image: ../figures/system_architecture.png. The SHA-256 verified fitted pipeline is loaded once during FastAPI startup. `GET /health` responds ready with model version; `POST /predict` returns probability, decision, saved threshold and version. Invalid fields/ranges/malformed JSON -> HTTP 422; missing/corrupted artifact or scoring failure -> HTTP 503. Unknown categories follow OHE ignore policy while drift checks monitor their frequency. No fake success fallback.

## Section 5. Benchmarking, Robustness & Monitoring

**Actual local HTTP requests to an API serving the {meta['data_source']} model**, sequential, after warm-up. **{bench['total_requests']}** measured, **{bench['successful_requests']}** successful, **{bench['failed_requests']}** failures. p50 **{bench['latency_p50_ms']:.2f} ms**, p95 **{bench['latency_p95_ms']:.2f} ms**, p99 **{bench['latency_p99_ms']:.2f} ms**, mean **{bench['latency_mean_ms']:.2f} ms**, throughput **{bench['requests_per_second']:.2f} req/s**. This is not a concurrent-load or production latency claim. Raw times are in `../metrics/benchmark_raw.csv`.

Automated Pytest: **{tests['tests']}** cases, **{tests['failures']}** failures and **{tests['errors']}** errors. Tests cover source schema, splits, train-only transformation, artifact equivalence, endpoint validation, corruption, unknown categories, missing TotalCharges, and benchmark integration. All figures and numeric outputs must agree with stored metrics.

Frozen training-bin PSI (epsilon smoothing) and two-sample KS monitor numeric data, while category TVD and unseen-rate track categorical distributions. Example alerts: PSI >=0.20, KS>=0.20, TVD>=0.20, missingness +5pp, unseen categories >=5%. Synthetic alteration produced {len(drift['alerts'])} alerts: {', '.join(drift['alerts'])}. **These are NOT real production observations or calibrated thresholds.** Track p95/p99, HTTP 422/5xx, throughput, resource consumption daily; track labeled AP, calibration and recall only after delayed labels become available. Retraining requires cause analysis and prospective evaluation.

## Section 6. Reproducibility, Repository & Conclusions

Run `python -m src.train`, `python -m pytest -q`, `python -m uvicorn serving.app:app`, `python -m serving.benchmark --requests 120 --warmup 12`, and `python -m scripts.build_report` after installing pinned `requirements.txt`. Full Windows/Unix commands are in README. See `rubric_checklist.md` for individual evidence files and outstanding requirements. **Final deliverable requires verified IBM training, matching benchmark, actual public repository and student details.**
'''
    extension=Path('reports/metrics/extended_evaluation.json')
    load=Path('reports/metrics/load_benchmark.json')
    if extension.exists() and load.exists() and meta['data_source']=='IBM Telco Customer Churn':
        x=json.loads(extension.read_text()); l=json.loads(load.read_text())
        txt=txt.replace('| Validation model | AP | ROC-AUC | Recall | F1-macro | Best t | Loss units |','| Validation model | AP | ROC-AUC | Recall @0.50 | F1-macro @0.50 | Best t | Loss at best t |')
        extra='\n### Extended validation diagnostics (no test reuse)\n\n'
        extra+='Recall@Precision, Brier score, reliability, permutation importance, train-only category EDA, bootstrap AP and cost sensitivity: `../metrics/extended_evaluation.json`. Figures: `../figures/eda_calibration.png`, `../figures/importance_cost.png`. These diagnostics do not alter the frozen model or threshold.\n\n'
        txt=txt.replace('## Section 4.',extra+'## Section 4.')
        extra='\n### Additional measured operational evidence\n\n'
        extra+='Four local load configurations and six payload stress scenarios: `../metrics/load_benchmark.json` and `../metrics/load_benchmark_raw.csv`. Request ID and JSON logs are implemented without payload content. GitHub Actions CI is configured but remote execution is not yet verified.\n\n'
        txt=txt.replace('## Section 6.',extra+'## Section 6.')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(txt,encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--final',action='store_true')
    p.add_argument('--student-name',default='')
    p.add_argument('--student-id',default='')
    p.add_argument('--repo',default='')
    a=p.parse_args()
    metrics=Path('reports/metrics'); artifacts=Path('artifacts')
    meta=json.loads((artifacts/'metadata.json').read_text())
    ev=json.loads((metrics/'evaluation.json').read_text())
    audit=json.loads((metrics/'data_audit.json').read_text())
    split=json.loads((metrics/'split_manifest.json').read_text())
    bench=json.loads((metrics/'benchmark_summary.json').read_text())
    drift=json.loads((metrics/'drift_synthetic_experiment.json').read_text()) if (metrics/'drift_synthetic_experiment.json').exists() else {'alerts':[]}
    tests=parse_tests(metrics/'pytest_results.xml')
    if a.final:
        if meta['data_source']!='IBM Telco Customer Churn' or meta['data_sha256']!=EXPECTED_SHA256:
            p.error('Refusing final report: canonical IBM dataset has not been verified and used')
        if bench.get('model_versions_seen')!=[meta['model_version']]:
            p.error('Refusing final report: API benchmark did not run on this exact evaluated model')
        if tests['failures'] or tests['errors'] or tests['tests']<17:
            p.error('Refusing final report: missing or failing automated tests')
        if (not a.student_name or not a.student_id or
           not re.fullmatch(r'https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/?',a.repo)):
            p.error('Refusing final report: real student identity and public GitHub URL required')
        safe_id=re.sub('[^A-Za-z0-9_-]','_',a.student_id)
        safe_name=re.sub('[^A-Za-z0-9_-]','_',a.student_name.strip().replace(' ','_'))
        pdf=Path('reports')/f'MLME_Assignment_{safe_id}_{safe_name}.pdf'
    else:
        pdf=Path('reports/MLME_Technical_Report_DRAFT.pdf')
    st=S()
    source=Path('reports/report_source/technical_report.md')
    build_markdown(meta,ev,audit,split,bench,drift,tests,a.repo,a.student_name,a.student_id,not a.final,source)
    doc=SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=45,leftMargin=45,
                           topMargin=52,bottomMargin=47,title='MLME Customer Churn - Technical Report',
                           author='BITS Pilani WILP Assignment Draft')
    doc.is_draft=not a.final
    story=report_content(st,meta,ev,audit,split,bench,drift,tests,a.repo,a.student_name,a.student_id,not a.final)
    doc.build(story,onFirstPage=page,onLaterPages=page)
    print('Generated:',pdf)
    print('Editable narrative:',source)

if __name__=='__main__':main()
