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
