import json,logging
import numpy as np
import pytest
from fastapi.testclient import TestClient
from serving.app import create_app
from scripts.extended_evaluation import recall_at_precision

def test_recall_at_precision_excludes_empty_prediction():
    result=recall_at_precision(np.array([0,1,1,0]),np.array([.9,.8,.7,.1]),.9)
    assert result['recall'] is None

def test_recall_at_precision_correct_operating_point():
    result=recall_at_precision(np.array([1,0,1,0]),np.array([.9,.8,.7,.1]),.6)
    assert result['recall']==1 and result['precision']==pytest.approx(2/3)

def test_request_id_unique_and_logged_without_payload(prepared,valid_payload,caplog):
    with caplog.at_level(logging.INFO,logger='serving.app'),TestClient(create_app(prepared/'artifacts')) as c:
        good=c.post('/predict',json=valid_payload); invalid=c.post('/predict',json={})
    assert (good.status_code,invalid.status_code)==(200,422)
    assert len(good.headers['X-Request-ID'])==32 and good.headers['X-Request-ID']!=invalid.headers['X-Request-ID']
    logs=[json.loads(x.message) for x in caplog.records if x.name=='serving.app' and x.message.startswith('{')]
    assert {x['status'] for x in logs}=={200,422}
    assert all('payload' not in x and 'latency_ms' in x for x in logs)

def test_degraded_prior_is_explicit_and_has_no_automatic_action(tmp_path,valid_payload):
    with TestClient(create_app(tmp_path,fallback_prior=.265368)) as c:
        assert c.get('/health').status_code==503
        r=c.post('/predict',json=valid_payload)
        assert r.status_code==200
        assert r.json()=={'risk_score':.265368,'churn_prediction':None,'threshold':None,'model_version':'fallback-prior-v1','fallback':True,'score_type':'configured_training_prior'}
        assert c.post('/predict',json={}).status_code==422

def test_normal_prediction_is_explicitly_uncalibrated(prepared,valid_payload):
    with TestClient(create_app(prepared/'artifacts',fallback_prior=.265368)) as c:
        body=c.post('/predict',json=valid_payload).json()
        assert body['fallback'] is False and body['score_type']=='uncalibrated_model_score'
        assert 'churn_probability' not in body

def test_invalid_fallback_configuration_rejected(tmp_path):
    with pytest.raises(ValueError):
        create_app(tmp_path,fallback_prior=1.1)
