"""Labelled synthetic simulation ONLY for development. Never report as IBM measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.data_pipeline import CATEGORICAL,NUMERIC

OPTIONS={
'gender':['Female','Male'],'Partner':['Yes','No'],'Dependents':['Yes','No'],
'PhoneService':['Yes','No'],'MultipleLines':['Yes','No','No phone service'],
'InternetService':['DSL','Fiber optic','No'],
'OnlineSecurity':['Yes','No','No internet service'],'OnlineBackup':['Yes','No','No internet service'],
'DeviceProtection':['Yes','No','No internet service'],'TechSupport':['Yes','No','No internet service'],
'StreamingTV':['Yes','No','No internet service'],'StreamingMovies':['Yes','No','No internet service'],
'Contract':['Month-to-month','One year','Two year'],
'PaperlessBilling':['Yes','No'],
'PaymentMethod':['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)']}

def make_fixture(n=500,seed=11):
    rng=np.random.default_rng(seed)
    d={c:rng.choice(v,n) for c,v in OPTIONS.items()}
    d['customerID']=[f'DEMO-{i:08d}' for i in range(n)]
    d['SeniorCitizen']=rng.binomial(1,.16,n)
    d['tenure']=rng.integers(0,73,n)
    d['MonthlyCharges']=np.round(rng.uniform(20,120,n),2)
    d['TotalCharges']=np.round(d['tenure']*d['MonthlyCharges']+rng.uniform(0,30,n),2).astype(str)
    d['TotalCharges'][:4]=[' ','','',' ']
    logits=-1.5+1.2*(d['Contract']=='Month-to-month')-0.02*d['tenure']+.008*(d['MonthlyCharges']-60)+.6*(d['InternetService']=='Fiber optic')
    probs=1/(1+np.exp(-logits))
    d['Churn']=np.where(rng.random(n)<probs,'Yes','No')
    return pd.DataFrame(d)[['customerID',*NUMERIC,*CATEGORICAL,'Churn']]

if __name__=='__main__':
    path=Path('data/raw/SYNTHETIC_DEMO_NOT_IBM.csv');path.parent.mkdir(exist_ok=True,parents=True)
    make_fixture().to_csv(path,index=False)
    print(f'Synthetic development fixture saved to {path}')
