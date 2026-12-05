"""FastAPI serving; unavailable/invalid artifacts fail closed with a 503 response."""
from contextlib import asynccontextmanager
from pathlib import Path
import json
import math
import os
import logging
import time
import uuid
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from .schemas import CustomerFeatures, PredictionResponse, HealthResponse
from src.data_pipeline import FEATURES, sha256_file

LOGGER=logging.getLogger(__name__)
# Uvicorn configures its own logger; explicitly enable the request event stream.
LOGGER.setLevel(logging.INFO)
if not LOGGER.handlers:
    handler=logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))
    LOGGER.addHandler(handler)


def create_app(model_dir: str|Path|None=None):
    artifact_dir=Path(model_dir or os.getenv('MODEL_DIR','artifacts'))

    @asynccontextmanager
    async def lifespan(app:FastAPI):
        app.state.runtime=None
        app.state.model_error=None
        try:
            meta=json.loads((artifact_dir/'metadata.json').read_text(encoding='utf-8'))
            schema=json.loads((artifact_dir/'input_schema.json').read_text(encoding='utf-8'))
            if schema['features']!=FEATURES:
                raise ValueError('input feature contract mismatch')
            if sha256_file(artifact_dir/'pipeline.joblib')!=meta['model_sha256']:
                raise ValueError('model artifact checksum mismatch')
            # Only load locally generated, trusted artifacts. Joblib files are executable if malicious.
            pipeline=joblib.load(artifact_dir/'pipeline.joblib')
            if list(pipeline.feature_names_in_)!=FEATURES:
                raise ValueError('model feature order mismatch')
            t=float(meta['decision_threshold'])
            if not 0<=t<=1: raise ValueError('invalid saved decision threshold')
            app.state.runtime={'pipeline':pipeline,'metadata':meta}
        except Exception as exc:
            app.state.model_error=f'{type(exc).__name__}: {exc}'
            LOGGER.exception('Model initialization failed (details only in server logs)')
        yield
        app.state.runtime=None

    app=FastAPI(title='Telco Customer Churn - MLME',version='1.0.0',lifespan=lifespan)

    @app.middleware('http')
    async def trace_request(request, call_next):
        request_id=uuid.uuid4().hex
        start=time.perf_counter_ns()
        status=500
        try:
            response=await call_next(request)
            status=response.status_code
            response.headers['X-Request-ID']=request_id
            return response
        finally:
            LOGGER.info(json.dumps({'event':'http_request','request_id':request_id,
                'route':request.scope.get('route').path if request.scope.get('route') else 'unmatched',
                'method':request.method,'status':status,'latency_ms':(time.perf_counter_ns()-start)/1e6}))

    @app.get('/health',response_model=HealthResponse)
    def health():
        runtime=app.state.runtime
        if runtime is None:
            raise HTTPException(503,detail={'status':'unavailable','model_ready':False})
        return HealthResponse(status='ready',model_ready=True,model_version=runtime['metadata']['model_version'])

    @app.post('/predict',response_model=PredictionResponse)
    def predict(customer:CustomerFeatures):
        runtime=app.state.runtime
        if runtime is None:
            raise HTTPException(503,detail='model_unavailable')
        try:
            values=customer.model_dump()
            frame=pd.DataFrame([[values[k] for k in FEATURES]],columns=FEATURES)
            probability=float(runtime['pipeline'].predict_proba(frame)[0,1])
            if not math.isfinite(probability) or not 0<=probability<=1:
                raise ValueError('model produced invalid probability')
        except Exception:
            LOGGER.exception('Inference failure; request rejected without false prediction')
            raise HTTPException(503,detail='model_scoring_failed') from None
        threshold=float(runtime['metadata']['decision_threshold'])
        return PredictionResponse(churn_probability=probability,
                churn_prediction=bool(probability>=threshold),
                threshold=threshold, model_version=runtime['metadata']['model_version'])

    return app

app=create_app()
