"""Stable external input/output contract (deliberately permits unseen category tokens)."""
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

class CustomerFeatures(BaseModel):
    model_config=ConfigDict(extra='forbid', strict=True)
    SeniorCitizen: int=Field(ge=0,le=1)
    tenure: int=Field(ge=0,le=150)
    MonthlyCharges: float=Field(ge=0,le=10000,allow_inf_nan=False)
    TotalCharges: float|None=Field(default=None,ge=0,le=1_000_000,allow_inf_nan=False)
    gender: StrictStr=Field(min_length=1,max_length=100)
    Partner: StrictStr=Field(min_length=1,max_length=100)
    Dependents: StrictStr=Field(min_length=1,max_length=100)
    PhoneService: StrictStr=Field(min_length=1,max_length=100)
    MultipleLines: StrictStr=Field(min_length=1,max_length=100)
    InternetService: StrictStr=Field(min_length=1,max_length=100)
    OnlineSecurity: StrictStr=Field(min_length=1,max_length=100)
    OnlineBackup: StrictStr=Field(min_length=1,max_length=100)
    DeviceProtection: StrictStr=Field(min_length=1,max_length=100)
    TechSupport: StrictStr=Field(min_length=1,max_length=100)
    StreamingTV: StrictStr=Field(min_length=1,max_length=100)
    StreamingMovies: StrictStr=Field(min_length=1,max_length=100)
    Contract: StrictStr=Field(min_length=1,max_length=100)
    PaperlessBilling: StrictStr=Field(min_length=1,max_length=100)
    PaymentMethod: StrictStr=Field(min_length=1,max_length=100)

    @field_validator('gender','Partner','Dependents','PhoneService','MultipleLines',
                     'InternetService','OnlineSecurity','OnlineBackup','DeviceProtection',
                     'TechSupport','StreamingTV','StreamingMovies','Contract',
                     'PaperlessBilling','PaymentMethod')
    @classmethod
    def strip_nonempty(cls,v):
        v=v.strip()
        if not v: raise ValueError('Category cannot be blank')
        return v

class PredictionResponse(BaseModel):
    risk_score:float=Field(ge=0,le=1,description="Uncalibrated model risk score, or configured training prior when fallback=true; not an individual calibrated probability.")
    churn_prediction:bool|None
    threshold:float|None=Field(ge=0,le=1)
    model_version:str
    fallback:bool=False
    score_type:str="uncalibrated_model_score"

class HealthResponse(BaseModel):
    status:str
    model_ready:bool
    model_version:str|None
