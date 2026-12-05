import numpy as np
import pandas as pd
import pytest
from scripts.generate_synthetic_fixture import make_fixture
from src.data_pipeline import FEATURES,load_dataset,stratified_split,audit_data
from src.train import preprocessing


def test_schema_and_audit(tmp_path):
    d=make_fixture()
    p=tmp_path/'fixture.csv';d.to_csv(p,index=False)
    a=load_dataset(p,verify_ibm_hash=False)
    assert a.shape==(500,21)
    assert set(FEATURES).isdisjoint({'customerID','Churn'})
    assert a['TotalCharges'].isna().sum()>=4
    assert audit_data(a)['customer_id_duplicates']==0


def test_schema_missing_column_rejected(tmp_path):
    d=make_fixture().drop(columns=['Churn'])
    p=tmp_path/'invalid.csv';d.to_csv(p,index=False)
    with pytest.raises(ValueError,match='Schema mismatch'):
        load_dataset(p,verify_ibm_hash=False)


def test_duplicate_id_rejected(tmp_path):
    d=make_fixture();d.loc[1,'customerID']=d.loc[0,'customerID']
    p=tmp_path/'invalid.csv';d.to_csv(p,index=False)
    with pytest.raises(ValueError,match='duplicate'):
        load_dataset(p,verify_ibm_hash=False)


def test_stratified_disjoint_splits():
    d=make_fixture(1000)
    s=stratified_split(d,seed=42)
    assert list(map(len,s.values()))==[700,150,150]
    assert len(set(s['train'])&set(s['val']))==0
    assert len(set(s['test'])&set(s['val']))==0
    assert len(set(s['test'])&set(s['train']))==0
    all_rate=d.Churn.eq('Yes').mean()
    for inds in s.values():
        assert abs(d.iloc[inds].Churn.eq('Yes').mean()-all_rate)<.025
    assert all(np.array_equal(s[k],stratified_split(d,42)[k]) for k in s)


def test_training_only_preprocessing_fit_not_full_dataset():
    d=make_fixture(200)
    d['TotalCharges'] = pd.to_numeric(d['TotalCharges'],errors='coerce')
    for c in FEATURES: assert c in d.columns
    train=d.iloc[:150][FEATURES].copy(); val=d.iloc[150:][FEATURES].copy()
    train['tenure']=10
    val['tenure']=1000
    prep=preprocessing().fit(train)
    scale=prep.named_transformers_['numeric'].named_steps['scale']
    # tenure in NUMERIC index 1: fit mean must ignore heldout 1000 values
    assert scale.mean_[1]==10
    assert prep.transform(val).shape[0]==len(val)
