"""Run: python -m src.train [--data ...] [--demo-synthetic] .
Demo flag is exclusively for engineering verification and cannot support IBM-data claims.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import hashlib, importlib.metadata, json, platform
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data_pipeline import (FEATURES, NUMERIC, CATEGORICAL, EXPECTED_SHA256,
    audit_data,load_dataset,save_json,sha256_file,stratified_split)
from .evaluate import calc_metrics,choose_threshold,decision_cost,make_figures


def preprocessing():
    return ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUMERIC),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
            ('encode',OneHotEncoder(handle_unknown='ignore'))]),CATEGORICAL)
    ],remainder='drop')


def models():
    return {
       'dummy_prior':DummyClassifier(strategy='prior'),
       'logistic_regression':LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42),
       'random_forest':RandomForestClassifier(n_estimators=150,min_samples_leaf=4,
            max_depth=12,class_weight='balanced_subsample',n_jobs=1,random_state=42)
    }


def drift_reference(training):
    ref={'n':int(len(training)),'numeric':{},'categorical':{}}
    for c in NUMERIC:
        v=training[c].dropna().astype(float).to_numpy()
        edges=np.unique(np.quantile(v,np.linspace(0,1,11)))
        # Quantiles are frozen from TRAIN ONLY and define alert reference bins.
        if len(edges)<2: edges=np.array([float(v[0])-.5,float(v[0])+.5])
        bins=np.r_[-np.inf,edges[1:-1],np.inf]
        counts=np.histogram(v,bins=bins)[0]
        ref['numeric'][c]={'bin_edges':bins[1:-1].tolist(),
            'bin_proportions':(counts/counts.sum()).tolist(),
            'reference_sample':v.tolist(), 'missing_rate':float(training[c].isna().mean())}
    for c in CATEGORICAL:
        freqs=training[c].fillna('__MISSING__').value_counts(normalize=True)
        ref['categorical'][c]={'frequencies':{str(k):float(v) for k,v in freqs.items()},
                               'missing_rate':float(training[c].isna().mean())}
    return ref


def train(data_path:Path, out:Path, report:Path, *, demo_synthetic:bool=False):
    out.mkdir(parents=True,exist_ok=True)
    report.mkdir(parents=True,exist_ok=True)
    df=load_dataset(data_path,verify_ibm_hash=not demo_synthetic)
    digest=sha256_file(data_path)
    indices=stratified_split(df,42)
    pieces={k:df.iloc[v].copy() for k,v in indices.items()}
    xs={k:p[FEATURES].copy() for k,p in pieces.items()}
    ys={k:p['Churn'].eq('Yes').astype(int).values for k,p in pieces.items()}
    fitted={}; valid_probs={}; comparisons={}; cost_grid={}
    for name, estimator in models().items():
        pipeline=Pipeline([('preprocess',preprocessing()),('classifier',estimator)])
        pipeline.fit(xs['train'],ys['train'])
        fitted[name]=pipeline
        p=pipeline.predict_proba(xs['val'])[:,1]
        valid_probs[name]=p
        comparisons[name]=calc_metrics(ys['val'],p,.5)
        best,curve=choose_threshold(ys['val'],p)
        comparisons[name]['validation_best_threshold']=best
        cost_grid[name]=curve
    # Validation-only selection: minimize assumed intervention loss; break ties by AP.
    best_name=min(comparisons,key=lambda n:(comparisons[n]['validation_best_threshold']['total_cost_units'],
                                     -comparisons[n]['average_precision'],n))
    best_threshold=comparisons[best_name]['validation_best_threshold']['threshold']
    # Exactly one test evaluation of the frozen selected fitted pipeline and threshold.
    selected=fitted[best_name]
    test_prob=selected.predict_proba(xs['test'])[:,1]
    test_metrics=calc_metrics(ys['test'],test_prob,best_threshold)
    test_metrics['cost_units'] = decision_cost(ys['test'],test_prob,best_threshold)
    test_metrics['always_churn_cost_units'] = float((ys['test']==0).sum())
    test_metrics['never_churn_cost_units'] = float((ys['test']==1).sum()*5)
    test_metrics['delta_vs_best_constant_cost_units']=test_metrics['cost_units']-min(test_metrics['always_churn_cost_units'],test_metrics['never_churn_cost_units'])
    # Group-level error analysis from the same frozen held-out predictions; no refitting.
    test_pred=(test_prob>=best_threshold).astype(int)
    group_errors={}
    groups={'Contract':xs['test']['Contract'].astype(str),
            'tenure_band':np.select([xs['test']['tenure']<=12,xs['test']['tenure']<=36],
                                    ['0-12','13-36'],default='37+')}
    for grouping,labels in groups.items():
        by_group={}
        labels=np.asarray(labels)
        for label in sorted(set(labels)):
            mask=(labels==label)
            yt=ys['test'][mask];p=test_pred[mask]
            fp=int(((yt==0)&(p==1)).sum())
            fn=int(((yt==1)&(p==0)).sum())
            negatives=int((yt==0).sum());positives=int((yt==1).sum())
            by_group[str(label)]={'n':int(mask.sum()),'positive_support':positives,
                'false_positive':fp,'false_negative':fn,
                'false_positive_rate':float(fp/negatives) if negatives else None,
                'false_negative_rate':float(fn/positives) if positives else None}
        group_errors[grouping]=by_group
    make_figures(ys['val'],valid_probs,ys['test'],test_prob,best_threshold,report.parent/'figures',label=('SYNTHETIC DEMO' if demo_synthetic else 'IBM Telco'))
    model_path=out/'pipeline.joblib'
    joblib.dump(selected,model_path)
    schema={'numeric':NUMERIC,'categorical':CATEGORICAL,'features':FEATURES,
            'required': [c for c in FEATURES if c!='TotalCharges'],
            'nullable':['TotalCharges'],'target':'Churn', 'id_excluded':'customerID'}
    model_hash=sha256_file(model_path)
    version=f'churn-v1-{digest[:10]}-{model_hash[:8]}'
    metadata={'model_version':version,'selected_model':best_name,'decision_threshold':best_threshold,
          'model_sha256':model_hash,'data_sha256':digest,'data_source':('synthetic_demo_NOT_IBM' if demo_synthetic else 'IBM Telco Customer Churn'),
          'dataset_url':('local synthetic fixture' if demo_synthetic else 'https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv'),
          'trained_at_utc':datetime.now(timezone.utc).isoformat(), 'random_seed':42,
          'python':platform.python_version(), 'platform':platform.platform(),
          'libraries':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','scipy','joblib']},
          'cost_assumptions':{'false_positive_units':1,'false_negative_units':5,
               'note':'illustrative, not company financial data'},
          'training_rows':len(xs['train']), 'validation_rows':len(xs['val']), 'test_rows':len(xs['test']),
          'artifact_note':'The exact fitted model tested is serialized without retraining.'}
    split_report={k:{'rows':len(v),'positive':int(ys[k].sum()),
                   'prevalence':float(ys[k].mean()),
                   'id_sha256':hashlib.sha256('\n'.join(sorted(pieces[k]['customerID'].tolist())).encode()).hexdigest()} for k,v in pieces.items()}
    save_json(out/'metadata.json',metadata)
    save_json(out/'input_schema.json',schema)
    save_json(out/'drift_reference.json',drift_reference(xs['train']))
    save_json(report/'data_audit.json',audit_data(df,source_hash=digest))
    save_json(report/'split_manifest.json',split_report)
    save_json(report/'test_error_analysis.json',{'source':metadata['data_source'],
        'selected_model':best_name,'selected_threshold':best_threshold,
        'grouped_test_errors':group_errors,
        'caveat':'Descriptive post-hoc group analysis on a small holdout; not model selection or fairness certification'})
    save_json(report/'evaluation.json',{'source':metadata['data_source'],
          'selection_objective':'minimum validation cost (FP=1, FN=5); AP tie-break',
          'validation_metrics_at_0_5':comparisons,'validation_threshold_cost_curves':cost_grid,
          'selection':{'model':best_name,'threshold':best_threshold},'heldout_test_metrics':test_metrics})
    print(json.dumps({'data_source':metadata['data_source'], 'split':split_report,
          'selected_model':best_name,'threshold':best_threshold,
          'test_metrics':test_metrics},indent=2))
    return metadata


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/raw/Telco-Customer-Churn.csv'))
    p.add_argument('--out',type=Path,default=Path('artifacts'))
    p.add_argument('--report',type=Path,default=Path('reports/metrics'))
    p.add_argument('--demo-synthetic',action='store_true',help='ONLY for labelled synthetic smoke-test evidence')
    a=p.parse_args()
    if a.demo_synthetic and 'synthetic' not in a.data.name.lower():
        p.error('Synthetic demo must use an explicitly named synthetic CSV')
    train(a.data,a.out,a.report,demo_synthetic=a.demo_synthetic)

if __name__=='__main__': main()
