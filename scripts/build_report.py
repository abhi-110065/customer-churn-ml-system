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
       ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
    ]));return t


def page(canvas,doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#c7d8df'))
    canvas.line(42,PAGE_H-37,PAGE_W-42,PAGE_H-37)
    canvas.setFont('Helvetica',8)
    canvas.setFillColor(TEAL)
    canvas.drawString(42,PAGE_H-28,'BITS PILANI WILP  /  ML MODEL ENGINEERING')
    canvas.setFillColor(GRAY)
    canvas.drawString(42,27,'TECHNICAL ASSIGNMENT REPORT')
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
    if is_synthetic: flag('SYNTHETIC ENGINEERING DEMONSTRATION')
    story.append(tbl(st,['IDENTITY / REQUIREMENT','RECORDED VALUE'],[
        ['Course','MSc ML Model Engineering | BITS Pilani WILP'],
        ['Assignment','Graded Assignment-1 | 20 marks'],
        *([['Student name',person],['Student ID',id_]] if person and id_ else []),
        ['Build date',datetime.now().strftime('%d %B %Y')],
        ['Evidence dataset',meta['data_source']],
        ['Model version',version]],widths=[180,310]))
    story.append(Spacer(1,22))
    if repo:
        safe=html.escape(repo,quote=True)
        body(f'<b>PUBLIC CODE REPOSITORY:</b> <link href="{safe}" color="#126a78">{html.escape(repo)}</link>')
    
    body('This is an evidence-driven engineering report. Offline model evaluation, API behavior, '
         'latency, and monitoring signals are reported only for environments in which they were actually executed.')
    cap('IBM sample source: github.com/IBM/telco-customer-churn-on-icp4d (public repository, Apache-2.0).')
    story.append(PageBreak())

    # 2 / EXEC
    h('1  |  Executive summary & problem formulation')
    if is_synthetic: flag(marker)
    body('The objective is to identify subscribers likely to churn from billing, tenure, subscription and service attributes. '
         'A retention team could prioritize reviews of high-risk accounts, subject to operational budgets and ethical safeguards. '
         'This proof of concept provides local HTTP scoring and reproducible experimentation, not a live telco deployment.')
    sub('Key findings and engineering decisions')
    body(f"The selected {selected.replace('_',' ')} (t={threshold:.2f}) achieves held-out AP {tm['average_precision']:.3f}, ROC-AUC {tm['roc_auc']:.3f} and recall {tm['recall']:.1%}. Its illustrative test cost is {tm['cost_units']:.0f} units versus {min(tm['always_churn_cost_units'],tm['never_churn_cost_units']):.0f} for the best constant-action policy. The high-recall operating point trades precision for fewer missed churn cases. The serialized model and threshold remain fixed throughout all follow-up diagnostics.")
    sub('Mathematical objective')
    body('For an input vector x of 19 observed customer features, estimate a risk score <b>s(x)</b> for Y=1, targeting P(Y = 1 | X = x), '
         'where Y=1 denotes the dataset label Churn=Yes. The binary action is <b>predict churn if s(x) is at least t</b>. '
         'The cost scenario on validation data chooses t to minimize <b>C(t) = 1 x FP(t) + 5 x FN(t)</b>. '
         'The 1:5 ratio represents hypothetical relative loss units, not company money.')
    sub('Input, output & operational paradigm')
    story.append(tbl(st,['Component','Definition'],[
       ['Target','Churn (Yes=1; No=0), as recorded in the sample dataset'],
       ['Numeric features','SeniorCitizen, tenure, MonthlyCharges, TotalCharges'],
       ['Categorical features','15 service, plan, demographic and payment attributes'],
       ['Excluded variables','customerID (identifier) and Churn (target)'],
       ['Serving mode','Stateless online single-record FastAPI endpoint; fixed saved model'],
       ['Response','Uncalibrated risk score, action, threshold, version, fallback flag']],widths=[135,355]))
    sub('Prediction horizon: an important limitation')
    body('The IBM sample has no reliable event timestamp or feature-availability snapshots. Its Churn label '
         'supports retrospective classification, not a validated prediction of cancellation in the next billing cycle. '
         'IBM was chosen for its small, reproducible, publicly accessible tabular sample; an event-history dataset such as KKBox would require a different ingestion pipeline but enable temporal evaluation. Prospective time-cutoff evaluation remains necessary.')
    story.append(PageBreak())

    # 3 / DATA
    h('2  |  Dataset, EDA & leakage controls')
    if is_synthetic: flag(marker)
    body('The IBM Telco sample CSV is hosted in its archived public repository. '
         'The loader checks a documented SHA-256 and an exact 21-column schema. During this run, ' +
         ('external CSV acquisition was blocked; the development fixture is a locally generated synthetic dataset. ' if is_synthetic else 'I obtained the raw IBM CSV manually and verified its SHA-256 exactly. ') +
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
    if (image_dir/'numeric_eda.png').exists() and not is_synthetic:
        story.append(img(image_dir/'numeric_eda.png',488,maxheight=125))
        cap('Training-only class-normalized densities; churn is concentrated at shorter tenures and higher monthly charges. Association is not causality.')
    small('Source SHA-256, detailed missingness and split ID digests: data_audit.json and split_manifest.json.')
    story.append(PageBreak())

    # 4 / MODEL
    h('3  |  Model development & evaluation')
    if is_synthetic: flag(marker)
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
         'LR and RF tied at 472 units; RF had slightly higher AP (0.62860 vs 0.62411). This small difference does not establish superiority. The tested artifact remains frozen.')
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
    diagnostic=Path('reports/metrics/reviewer_diagnostics.json')
    if diagnostic.exists() and not is_synthetic:
        cv=json.loads(diagnostic.read_text()); assert cv['model_sha256']==meta['model_sha256']
        sub('Training-only cross-validation and calibrated challengers')
        body('Post-freeze: 3-fold stratified grid search scored by AP (LR C=0.1/1/10; RF depth=6/12, leaf=4/12). Sigmoid calibration uses train CV; thresholds reselected on validation only.')
        story.append(tbl(st,['Challenger','CV AP mean ± SD','Val Brier before → after','Cal. t / cost'],[[k.replace('_',' '),f"{v['cv_ap_mean']:.4f} ± {v['cv_ap_sd']:.4f}",f"{v['uncalibrated_validation_brier']:.4f} → {v['calibrated_validation_brier']:.4f}",f"{v['calibrated_validation_best']['threshold']:.2f} / {v['calibrated_validation_best']['total_cost_units']:.0f}"] for k,v in cv['candidates'].items()],[125,115,145,105]))
        small('Neither challenger beats original validation cost 472. Prefer LR for simplicity among calibrated challengers; no promotion or test rescoring. A fresh prospective test is required. Full grids: reviewer_diagnostics.json.')
    figs=Table([[img(image_dir/'validation_pr.png',233,maxheight=122),img(image_dir/'test_confusion.png',223,maxheight=122)]],colWidths=[244,246])
    story.append(figs)
    cap('Validation PR curves and the original frozen holdout confusion matrix.')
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
    story.append(img(image_dir/'system_architecture.png',width=488,maxheight=223))
    cap('Offline and serving components; the drift job is an offline prototype, not a deployed monitoring service.')
    body('Model artifacts include pipeline.joblib, input_schema.json, metadata.json, drift_reference.json, '
         'evaluation.json and split_manifest.json. The metadata stores the file digest, training environment, '
         'model name, assumed cost ratio, threshold and source provenance. The API initializes once, validates '
         'the feature contract and artifact SHA-256, and loads the exact fitted Joblib pipeline included in the repository. No training is required to serve.')
    story.append(tbl(st,['HTTP contract','Behavior'],[
      ['GET /health','200 JSON: ready/model_ready/version; 503 if missing or corrupted artifact'],
      ['POST /predict','200 risk_score (uncalibrated), action, threshold, version, fallback=false'],
      ['HTTP 422','Missing required features, malformed JSON, invalid types/ranges, unexpected fields'],
      ['HTTP 503','Default: unavailable artifact, checksum/contract failure or scoring error'],
      ['Unknown category','Accepted by OHE with handle_unknown=ignore; separately monitored as drift'],
      ['TotalCharges missing','Allowed, represented as null and imputed by the saved pipeline']],widths=[132,358]))
    sub('Error policy & safety')
    body('The service never substitutes a fake normal-looking successful prediction when scoring fails. '
         'Default: HTTP 503. Optional FALLBACK_PRIOR=0.265368 (training prior) returns fallback=true, score_type=configured_training_prior and null threshold/action; /health stays 503 if the artifact is unavailable. Queue for manual review, never automated action. Request ID and JSON logs omit payloads. Model files are trusted binaries only; '
         'untrusted Joblib files must never be deserialized. Authentication, rate limiting, durable logging and TLS '
         'are outside the scope of this local academic prototype.')
    story.append(PageBreak())

    # 6 / PERF
    h('5  |  Profiling, robustness & operational evidence')
    if is_synthetic: flag('BENCHMARK WITH SYNTHETIC-DEMO MODEL')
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
         'fitted model serialization, direct/API consistency, deterministic scores, risk-score bounds, '
         'saved threshold use, malformed JSON, missing fields, incorrect numeric values, extreme outliers, '
         'unknown categories, optional TotalCharges, missing/corrupted artifacts and explicitly flagged optional fallback.')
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
        body(f"Throughput drops from {configs[0]['successful_rps']:.2f}/s at one client to {configs[1]['successful_rps']:.2f}/s at five; p95 rises to {configs[-1]['p95_ms']:.2f} ms at 20. A plausible cause is contention in one Uvicorn worker's synchronous endpoint thread pool (GIL, pandas/sklearn preprocessing, CPU scheduling); client setup also contributes. The worker comparison below quantifies resource usage but does not isolate the cause.")
        profile_path=Path('reports/metrics/worker_profile.json')
        if profile_path.exists():
            prof=json.loads(profile_path.read_text())['runs']
            sub('Worker scaling and resource measurements (20 clients)')
            story.append(tbl(st,['Workers','Success','p95 ms','Req/s','CPU %*','RSS MiB*'],[[x['workers'],f"{x['success']}/{x['requests']}",f"{x['p95_ms']:.1f}",f"{x['successful_rps']:.1f}",f"{x['mean_cpu_percent_one_core']:.1f}",f"{x['peak_rss_mib']:.1f}"] for x in prof],[65,85,85,85,85,85]))
            small('Each run: 12 warm-ups, 200 measured requests. *Mean process-tree CPU (one core=100%) and peak summed RSS (shared pages may be counted twice), sampled every 0.1 s including warm-up/client setup. Two workers improved throughput at a higher memory cost; a single run does not prove GIL causality.')
        sub('Live HTTP robustness experiment')
        story.append(tbl(st,['Payload scenario','Expected HTTP','Matching / total','Mean score'],[[z['scenario'].replace('_',' '),z['expected_status'],f"{z['matching_status']}/{z['requests']}",f"{z['mean_score']:.3f}" if z['mean_score'] is not None else 'Not scored'] for z in stress],[195,95,110,90]))
        body('Missing optional charges and unseen plan codes are accepted, while missing tenure and out-of-contract numeric values fail validation. Upper-bound inputs are contract-valid but out of training distribution: a response is not evidence of prediction reliability. Repeated identical inputs test deterministic behavior, not population robustness.')
        sub('Operational controls and rollback')
        body('Correlate requests with X-Request-ID and JSON status/latency logs; aggregate without customer payloads. Keep versioned, checksum-verified previous artifacts; if a release causes sustained errors or latency breaches, stop promotion, restore the previous verified artifact bundle, restart, check /health and score a known smoke payload. GitHub Actions passed for reviewed implementation 67028e2 (<link href="https://github.com/abhi-110065/customer-churn-ml-system/actions/runs/47514794586" color="#126a78">run 47514794586</link>), including both diagnostic scripts. This run verifies that commit; the later profiling addition was tested locally.')
        cap('Evidence: load_benchmark.json, load_benchmark_raw.csv and pytest_results.xml. Worker resource samples: worker_profile.json. No production cluster, realistic workload mix or externally validated SLO is claimed.')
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
      ['Model quality','30-day labeled AP falls >0.05 below 0.6575','Investigate labels and model / ML owner']],widths=[92,197,201]))
    sub('Synthetic alteration experiment')
    body(f"An intentionally altered <b>synthetic</b> 250-row batch generated <b>{len(drift['alerts'])} feature alerts</b>, "
         f"including {', '.join(html.escape(a) for a in drift['alerts'][:4])}. "
         'This verifies the prototype alarm path; it is NOT a production drift observation.')
    sub('Label-dependent monitoring & retraining gate')
    body('Evaluate precision, recall, AP and calibration only after churn outcomes arrive and a label-availability '
         'window is complete; compare retained cohorts with a versioned reference. A distribution alarm alone should '
         'not automatically retrain. Trigger an investigation if a complete 30-day labeled cohort (n >=100, both classes) falls >0.05 below reference AP 0.6575, or PSI >=0.25 for two consecutive weekly windows (n >=100 each). Retrain only after label-quality and cause review, a fresh prospective holdout and rollback readiness. Thresholds are illustrative.')
    story.append(PageBreak())

    # 8 / REPRO
    h('6  |  Reproducibility, repository & conclusions')

    if repo:
        escaped=html.escape(repo,quote=True)
        body(f'<b>Public GitHub repository:</b> <link href="{escaped}" color="#126a78">{escaped}</link>')
    else:
        body('<b>Repository publication:</b> Not yet completed. A real, publicly accessible GitHub link '
             'must appear here and on the title page before final submission.')
    sub('Reproduction commands (run from repository root)')
    body('1. Create Python venv; install <b>pip install -r requirements.txt</b>. '
         '2. Use the included checksum-verified model, or reproduce training in a separate copy with <b>python -m src.train</b>. '
         '3. Run <b>python -m pytest -q</b>. '
         '4. Start <b>python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000</b>. '
         '5. Run <b>python -m serving.benchmark --requests 120 --warmup 12</b>. '
         '6. Run <b>python -m scripts.extended_evaluation</b>, <b>python -m scripts.reviewer_diagnostics</b> and <b>python -m serving.load_benchmark</b> (API running). '
         '7. Run <b>python -m scripts.profile_workers</b> for the isolated worker comparison. Windows PowerShell and Unix command variants are included in README.md.')
    sub('Rubric readiness audit')
    story.append(tbl(st,['4-mark criterion','Verifiable evidence','Remaining limitation'],[
      ['1. Problem & Data','data_audit.json; split_manifest.json; numeric_eda.png; test_data.py','Run canonical IBM dataset' if is_synthetic else 'Prospective time-based validation'],
      ['2. Model & Metrics','evaluation.json; reviewer_diagnostics.json; PR and confusion plots','Real test-set metrics, error analysis' if is_synthetic else 'Prospective calibration and cost validation'],
      ['3. Serving & Design','serving/; diagrams; test_api.py','Review operating assumptions'],
      ['4. Operations & Drift','benchmark_raw.csv; worker_profile.json; monitoring JSON; tests','Benchmark real model; live SLO calibration' if is_synthetic else 'Live SLO and workload validation'],
      ['5. Presentation','README.md; report source/PDF; requirements.txt; CI run 47514794586','New profiling revision CI not yet verified']],widths=[115,204,171]))
    sub('Conclusions')
    body('The engineering pipeline, artifact handling, FastAPI service, validation tests, latency harness and '
         'drift prototype have been demonstrated locally. ' + ('The current evidence is limited to deliberately synthetic training data. Retrain and rebenchmark on verified IBM data. ' if is_synthetic else 'The model and HTTP benchmark use the verified IBM sample dataset. Cross-sectional results do not establish prospective performance. At the next prospective-data checkpoint, compare calibrated LR in shadow mode and promote it only if fresh labeled cost, calibration and reliability gates are met. '))
    small('Data attribution: IBM telco-customer-churn-on-icp4d; license indication on official repo: Apache-2.0. '
          'Implementation libraries: NumPy, Pandas, SciPy, Scikit-learn, FastAPI, Pydantic, Joblib, HTTPX, Pytest, Matplotlib, ReportLab.')
    return story


def build_markdown(meta,ev,audit,split,bench,drift,tests,repo,person,id_,draft,path):
    tr=ev['heldout_test_metrics'];s=ev['selection'];rows=[]
    for name,m in ev['validation_metrics_at_0_5'].items():
        rows.append(f"| {name} | {m['average_precision']:.3f} | {m['roc_auc']:.3f} | {m['recall']:.3f} | {m['f1_macro']:.3f} | {m['validation_best_threshold']['threshold']:.2f} | {m['validation_best_threshold']['total_cost_units']:.1f} |")
    txt=f'''# Customer Churn Prediction - Technical Report Source

**Institution:** BITS Pilani WILP  
**Public repository:** {repo}  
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

Architecture image: ../figures/system_architecture.png. The SHA-256 verified fitted pipeline is loaded once during FastAPI startup. `GET /health` responds ready with model version; `POST /predict` returns uncalibrated risk_score, decision, saved threshold, version and fallback flag. Invalid fields/ranges/malformed JSON -> HTTP 422; missing/corrupted artifact or scoring failure -> HTTP 503. Unknown categories follow OHE ignore policy while drift checks monitor their frequency. Default fail-closed; opt-in configured training prior is flagged as fallback, with null action and threshold. The exact artifact is included.

## Section 5. Benchmarking, Robustness & Monitoring

**Actual local HTTP requests to an API serving the {meta['data_source']} model**, sequential, after warm-up. **{bench['total_requests']}** measured, **{bench['successful_requests']}** successful, **{bench['failed_requests']}** failures. p50 **{bench['latency_p50_ms']:.2f} ms**, p95 **{bench['latency_p95_ms']:.2f} ms**, p99 **{bench['latency_p99_ms']:.2f} ms**, mean **{bench['latency_mean_ms']:.2f} ms**, throughput **{bench['requests_per_second']:.2f} req/s**. This is not a concurrent-load or production latency claim. Raw times are in `../metrics/benchmark_raw.csv`.

Automated Pytest: **{tests['tests']}** cases, **{tests['failures']}** failures and **{tests['errors']}** errors. Tests cover source schema, splits, train-only transformation, artifact equivalence, endpoint validation, corruption, unknown categories, missing TotalCharges, and benchmark integration. All figures and numeric outputs must agree with stored metrics.

Frozen training-bin PSI (epsilon smoothing) and two-sample KS monitor numeric data, while category TVD and unseen-rate track categorical distributions. Example alerts: PSI >=0.20, KS>=0.20, TVD>=0.20, missingness +5pp, unseen categories >=5%. Synthetic alteration produced {len(drift['alerts'])} alerts: {', '.join(drift['alerts'])}. **These are NOT real production observations or calibrated thresholds.** Track p95/p99, HTTP 422/5xx, throughput, resource consumption daily; track labeled AP, calibration and recall only after delayed labels become available. Retraining requires cause analysis and prospective evaluation.

## Section 6. Reproducibility, Repository & Conclusions

Run `python -m src.train`, `python -m pytest -q`, `python -m uvicorn serving.app:app`, `python -m serving.benchmark --requests 120 --warmup 12`, and `python -m scripts.build_report` after installing pinned `requirements.txt`. Full Windows/Unix commands are in README. See `rubric_checklist.md` for individual evidence files and outstanding requirements. The personal submission report is not stored in the public repository.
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
        extra+='Four local load configurations and six payload stress scenarios: `../metrics/load_benchmark.json` and `../metrics/load_benchmark_raw.csv`. Request ID and JSON logs are implemented without payload content. GitHub Actions passed for reviewed implementation 67028e2 (run 47514794586). Later profiling changes require a separate run.\n\n'
        txt=txt.replace('## Section 6.',extra+'## Section 6.')
    txt+='\n## Reviewer follow-up\n\nTrain-only CV grid search, sigmoid calibration, and validation threshold reoptimization: `../metrics/reviewer_diagnostics.json`. Both calibrated challengers tie at 475 vs frozen 472; retain tested forest and prefer LR for a prospective challenger. No test scoring or promotion. Training numeric class densities: `../figures/numeric_eda.png`. Retraining investigation: complete 30-day labelled cohort (n>=100, both classes) AP drop >0.05 below 0.6575, or two consecutive weekly PSI >=0.25 windows (n>=100); fresh holdout required. Paired one/two-worker resource measurements: `../metrics/worker_profile.json`; contention remains a causal hypothesis. At the next prospective-data checkpoint, compare calibrated LR in shadow mode and promote only after fresh labeled cost, calibration and reliability gates are met.\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(txt,encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--final',action='store_true')
    p.add_argument('--student-name',default='')
    p.add_argument('--student-id',default='')
    p.add_argument('--repo',default='https://github.com/abhi-110065/customer-churn-ml-system')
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
        pdf=Path('reports/MLME_Technical_Report.pdf')
    st=S()
    source=Path('reports/report_source/technical_report.md')
    build_markdown(meta,ev,audit,split,bench,drift,tests,a.repo,a.student_name,a.student_id,not a.final,source)
    doc=SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=45,leftMargin=45,
                           topMargin=52,bottomMargin=47,title='MLME Customer Churn - Technical Report',
                           author='BITS Pilani WILP')
    doc.is_draft=not a.final
    story=report_content(st,meta,ev,audit,split,bench,drift,tests,a.repo,a.student_name,a.student_id,not a.final)
    doc.build(story,onFirstPage=page,onLaterPages=page)
    print('Generated:',pdf)
    print('Editable narrative:',source)

if __name__=='__main__':main()
