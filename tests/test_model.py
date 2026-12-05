import json
import joblib
import numpy as np
import pandas as pd
from serving.benchmark import EXAMPLE
from src.data_pipeline import FEATURES,sha256_file
from src.evaluate import calc_metrics,choose_threshold,decision_cost
from src.monitoring import psi_on_reference_bins,compute_drift
from scripts.generate_synthetic_fixture import make_fixture


def test_serialized_pipeline_matches_digest_and_inference(prepared):
    directory=prepared/'artifacts'
    meta=json.loads((directory/'metadata.json').read_text())
    assert sha256_file(directory/'pipeline.joblib')==meta['model_sha256']
    pipeline=joblib.load(directory/'pipeline.joblib')
    frame=pd.DataFrame([[EXAMPLE[k] for k in FEATURES]],columns=FEATURES)
    p1=pipeline.predict_proba(frame)[0,1]
    p2=joblib.load(directory/'pipeline.joblib').predict_proba(frame)[0,1]
    assert 0<=p1<=1 and p1==p2


def test_metrics_and_cost_are_correct():
    y=np.array([0,0,1,1]);prob=np.array([.1,.9,.3,.8])
    m=calc_metrics(y,prob,.5)
    assert m['confusion_matrix']==[[1,1],[1,1]]
    assert decision_cost(y,prob,.5,1,5)==6
    best,grid=choose_threshold(y,prob)
    assert best['threshold'] in [r['threshold'] for r in grid]
    assert best['total_cost_units']==min(x['total_cost_units'] for x in grid)


def test_excluded_identifiers_and_frozen_artifact(prepared):
    schema=json.loads((prepared/'artifacts/input_schema.json').read_text())
    meta=json.loads((prepared/'artifacts/metadata.json').read_text())
    assert 'customerID' not in schema['features']
    assert 'Churn' not in schema['features']
    assert meta['data_source']=='synthetic_demo_NOT_IBM'
    data=json.loads((prepared/'reports/metrics/evaluation.json').read_text())
    assert data['selection']['model']==meta['selected_model']
    assert data['selection']['threshold']==meta['decision_threshold']


def test_frozen_bin_psi_zero_when_distributions_identical():
    ref=[.2,.3,.5]; val=np.array([0,0,1,1,1,2,2,2,2,2])
    assert abs(psi_on_reference_bins(ref,val,[.5,1.5]))<1e-10


def test_synthetic_alteration_raises_drift_alert(prepared):
    ref=json.loads((prepared/'artifacts/drift_reference.json').read_text())
    d=make_fixture(n=250,seed=81)
    d['tenure']=0
    d['Contract']='Novel contract name'
    out=compute_drift(ref,d)
    assert any(a.startswith('tenure:') for a in out['alerts'])
    assert any(a.startswith('Contract:') for a in out['alerts'])
    assert out['categorical']['Contract']['unseen_category_rate']>0.9


def test_error_analysis_is_grouped_from_frozen_test(prepared):
    d=json.loads((prepared/'reports/metrics/test_error_analysis.json').read_text())
    eval_=json.loads((prepared/'reports/metrics/evaluation.json').read_text())
    assert d['selected_model']==eval_['selection']['model']
    test_rows=json.loads((prepared/'reports/metrics/split_manifest.json').read_text())['test']['rows']
    for group in d['grouped_test_errors'].values():
        assert sum(row['n'] for row in group.values())==test_rows
        assert all(row['false_negative']<=row['positive_support'] for row in group.values())
