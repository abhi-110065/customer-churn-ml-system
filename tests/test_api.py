import json, shutil
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from serving.app import create_app
from src.data_pipeline import FEATURES

@pytest.fixture
def client(prepared):
    with TestClient(create_app(prepared/'artifacts')) as c:
        yield c


def test_health_ready_with_version(client):
    r=client.get('/health')
    assert r.status_code==200
    assert r.json()['model_ready'] is True
    assert r.json()['model_version'].startswith('churn-v1-')


def test_valid_prediction_probability_bounds_and_threshold(client,valid_payload):
    r=client.post('/predict',json=valid_payload)
    assert r.status_code==200,r.text
    j=r.json()
    assert 0<=j['churn_probability']<=1
    assert j['churn_prediction']==(j['churn_probability']>=j['threshold'])
    assert 0<=j['threshold']<=1


def test_deterministic_and_matches_direct_pipeline(client,prepared,valid_payload):
    r1=client.post('/predict',json=valid_payload).json()
    r2=client.post('/predict',json=valid_payload).json()
    assert r1==r2
    model=joblib.load(prepared/'artifacts/pipeline.joblib')
    frame=pd.DataFrame([[valid_payload[k] for k in FEATURES]],columns=FEATURES)
    assert r1['churn_probability']==pytest.approx(model.predict_proba(frame)[0,1])


def test_missing_required_field_422(client,valid_payload):
    valid_payload.pop('tenure')
    assert client.post('/predict',json=valid_payload).status_code==422


def test_numeric_string_rejected(client,valid_payload):
    valid_payload['MonthlyCharges']='many'
    assert client.post('/predict',json=valid_payload).status_code==422


def test_invalid_numeric_range_422(client,valid_payload):
    valid_payload['tenure']=-1
    assert client.post('/predict',json=valid_payload).status_code==422


def test_outlier_rejected_422(client,valid_payload):
    valid_payload['MonthlyCharges']=999999
    assert client.post('/predict',json=valid_payload).status_code==422


def test_unseen_category_graceful(client,valid_payload):
    valid_payload['Contract']='unexpected-new-contract'
    r=client.post('/predict',json=valid_payload)
    assert r.status_code==200
    assert 0<=r.json()['churn_probability']<=1


def test_missing_totalcharges_is_supported(client,valid_payload):
    valid_payload.pop('TotalCharges')
    assert client.post('/predict',json=valid_payload).status_code==200


def test_unexpected_field_rejected(client,valid_payload):
    valid_payload['customerID']='SURPRISE'
    assert client.post('/predict',json=valid_payload).status_code==422


def test_malformed_json_422(client):
    r=client.post('/predict',content='{not-json',headers={'content-type':'application/json'})
    assert r.status_code==422


def test_missing_artifact_causes_503(tmp_path,valid_payload):
    with TestClient(create_app(tmp_path)) as c:
        assert c.get('/health').status_code==503
        assert c.post('/predict',json=valid_payload).status_code==503


def test_corrupted_artifact_fails_closed(tmp_path,prepared,valid_payload):
    d=tmp_path/'art';d.mkdir()
    shutil.copy(prepared/'artifacts/metadata.json',d/'metadata.json')
    shutil.copy(prepared/'artifacts/input_schema.json',d/'input_schema.json')
    (d/'pipeline.joblib').write_bytes(b'CORRUPTED FILE')
    with TestClient(create_app(d)) as c:
        assert c.get('/health').status_code==503
        assert c.post('/predict',json=valid_payload).status_code==503


def test_saved_threshold_is_used_not_default_point5(client,prepared,valid_payload):
    meta=json.loads((prepared/'artifacts/metadata.json').read_text())
    assert client.post('/predict',json=valid_payload).json()['threshold']==meta['decision_threshold']
