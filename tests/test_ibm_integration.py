"""Check the actual persisted model without refitting or evaluating held-out labels."""
import json
from pathlib import Path
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from serving.app import create_app
from serving.benchmark import EXAMPLE
from src.data_pipeline import FEATURES, EXPECTED_SHA256, sha256_file


def test_ibm_artifact_integration():
    root=Path('artifacts')
    if not (root/'pipeline.joblib').exists():
        pytest.skip('Run IBM training to generate the deployment artifact')
    meta=json.loads((root/'metadata.json').read_text())
    if meta['data_source']!='IBM Telco Customer Churn':
        pytest.skip('IBM integration requires the IBM artifact')
    assert meta['data_sha256']==EXPECTED_SHA256
    assert sha256_file(root/'pipeline.joblib')==meta['model_sha256']
    pipeline=joblib.load(root/'pipeline.joblib')
    frame=pd.DataFrame([[EXAMPLE[k] for k in FEATURES]],columns=FEATURES)
    p=float(pipeline.predict_proba(frame)[0,1])
    with TestClient(create_app(root)) as client:
        assert client.get('/health').json()['model_version']==meta['model_version']
        r=client.post('/predict',json=EXAMPLE)
        assert r.status_code==200
        j=r.json()
        assert j['churn_probability']==pytest.approx(p)
        assert j['threshold']==meta['decision_threshold']
        assert j['churn_prediction']==(p>=meta['decision_threshold'])
        assert j['model_version']==meta['model_version']
