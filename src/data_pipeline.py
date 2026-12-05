"""IBM Telco dataset ingestion, schema audit, feature contract and leakage-safe split."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import requests
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

URL = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
# Verified on the source CSV; fail closed if the upstream file is silently replaced.
EXPECTED_SHA256 = '16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91'
NUMERIC = ['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']
CATEGORICAL = ['gender','Partner','Dependents','PhoneService','MultipleLines',
 'InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport',
 'StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod']
FEATURES = NUMERIC + CATEGORICAL
EXPECTED_COLUMNS = {'customerID', 'Churn', *FEATURES}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def acquire_dataset(path: Path, source_url: str = URL, expected_sha: str = EXPECTED_SHA256) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            resp = requests.get(source_url, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f'Official IBM CSV download failed: {exc}. Download manually from {source_url} to {path}') from exc
        temp = path.with_suffix('.partial')
        temp.write_bytes(resp.content)
        if hashlib.sha256(resp.content).hexdigest() != expected_sha:
            temp.unlink(missing_ok=True)
            raise ValueError('Source CSV checksum mismatch; refusing unexpected dataset version')
        temp.replace(path)
    actual = sha256_file(path)
    if actual != expected_sha:
        raise ValueError(f'Dataset SHA256 mismatch: {actual}, expected {expected_sha}; do not train without checking source')
    return path


def load_dataset(path: Path, *, verify_ibm_hash: bool = True) -> pd.DataFrame:
    if verify_ibm_hash:
        acquire_dataset(Path(path))
    df = pd.read_csv(path, dtype={'customerID': 'string', 'TotalCharges': 'string'})
    missing = EXPECTED_COLUMNS - set(df.columns)
    extra = set(df.columns) - EXPECTED_COLUMNS
    if missing or extra:
        raise ValueError(f'Schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}')
    if df['customerID'].isna().any() or df['customerID'].duplicated().any():
        raise ValueError('Null or duplicate customer identifiers')
    if not set(df['Churn'].dropna().unique()).issubset({'Yes','No'}) or df['Churn'].isna().any():
        raise ValueError('Target Churn must contain only Yes/No with no nulls')
    if not {'Yes','No'}.issubset(set(df['Churn'].unique())):
        raise ValueError('Both target classes are required')
    df = df.copy()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].replace(r'^\s*$', np.nan, regex=True), errors='raise')
    for c in CATEGORICAL:
        df[c] = df[c].astype('string').str.strip().replace('', pd.NA).astype(object)
        df[c] = df[c].where(pd.notna(df[c]), np.nan)
    if (df[['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']] < 0).any().any():
        raise ValueError('Negative numeric value is outside supported domain')
    if not df['SeniorCitizen'].isin([0,1]).all():
        raise ValueError('SeniorCitizen must be 0 or 1')
    return df


def audit_data(df: pd.DataFrame, *, source_hash: str | None = None) -> dict:
    y = df['Churn'].eq('Yes')
    return {
        'rows': int(len(df)), 'columns_in_raw': int(df.shape[1]),
        'feature_count': len(FEATURES), 'positive_count': int(y.sum()),
        'negative_count': int((~y).sum()), 'positive_prevalence': float(y.mean()),
        'customer_id_duplicates': int(df['customerID'].duplicated().sum()),
        'exact_duplicate_rows': int(df.duplicated().sum()),
        'missing_by_feature': {c:int(df[c].isna().sum()) for c in FEATURES},
        'numeric_features': NUMERIC, 'categorical_features': CATEGORICAL,
        'removed_from_training': ['customerID', 'Churn'],
        'dataset_sha256': source_hash,
        'time_feature_available': False,
        'leakage_note': 'customerID and target excluded; feature preprocessing fit only on training fold; no timestamp is present; cross-sectional evaluation cannot establish future churn forecasting performance',
    }


def stratified_split(df: pd.DataFrame, seed: int = 42):
    y = df['Churn'].eq('Yes').astype(int)
    indices = np.arange(len(df))
    train_val, test = train_test_split(indices, test_size=.15, stratify=y, random_state=seed)
    # 15 percentage points of the total => 15/85 of remaining 85%.
    train, val = train_test_split(train_val, test_size=(.15/.85), stratify=y.iloc[train_val], random_state=seed)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert len(train)+len(val)+len(test) == len(df)
    return {'train':np.asarray(sorted(train)), 'val':np.asarray(sorted(val)), 'test':np.asarray(sorted(test))}


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
