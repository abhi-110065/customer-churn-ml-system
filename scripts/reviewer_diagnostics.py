"""Train-only CV/calibration; validation-only challenger study; no test scoring or promotion."""
from pathlib import Path
import json, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, brier_score_loss
from src.data_pipeline import load_dataset, stratified_split, FEATURES, sha256_file, save_json
from src.train import preprocessing, models
from src.evaluate import choose_threshold

def main():
    art=Path('artifacts'); met=Path('reports/metrics'); figs=Path('reports/figures')
    meta=json.loads((art/'metadata.json').read_text()); digest=sha256_file(art/'pipeline.joblib'); assert digest==meta['model_sha256']
    data=load_dataset(Path('data/raw/Telco-Customer-Churn.csv')); idx=stratified_split(data,42); manifest=json.loads((met/'split_manifest.json').read_text())
    for key in ('train','val'):
        assert hashlib.sha256('\n'.join(sorted(data.iloc[idx[key]].customerID)).encode()).hexdigest()==manifest[key]['id_sha256']
    train=data.iloc[idx['train']]; val=data.iloc[idx['val']]; X,y=train[FEATURES],train.Churn.eq('Yes').astype(int); V,z=val[FEATURES],val.Churn.eq('Yes').astype(int)
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
    grids={'logistic_regression':{'classifier__C':[.1,1,10]},'random_forest':{'classifier__max_depth':[6,12],'classifier__min_samples_leaf':[4,12]}}
    results={}
    for name,grid in grids.items():
        pipe=Pipeline([('preprocess',preprocessing()),('classifier',models()[name])])
        search=GridSearchCV(pipe,grid,scoring='average_precision',cv=cv,n_jobs=1,refit=True,error_score='raise').fit(X,y)
        uncal=search.predict_proba(V)[:,1]; calibrated=CalibratedClassifierCV(search.best_estimator_,method='sigmoid',cv=cv,ensemble=False).fit(X,y); p=calibrated.predict_proba(V)[:,1]
        t,_=choose_threshold(z.to_numpy(),p); u,_=choose_threshold(z.to_numpy(),uncal)
        results[name]={'best_parameters':search.best_params_,'cv_ap_mean':float(search.best_score_), 'cv_ap_sd':float(search.cv_results_['std_test_score'][search.best_index_]),'grid_results':[{'params':params,'mean_ap':float(mu),'sd_ap':float(sd)} for params,mu,sd in zip(search.cv_results_['params'],search.cv_results_['mean_test_score'],search.cv_results_['std_test_score'])],'uncalibrated_validation_ap':float(average_precision_score(z,uncal)), 'uncalibrated_validation_brier':float(brier_score_loss(z,uncal)), 'uncalibrated_validation_best':u,'calibrated_validation_ap':float(average_precision_score(z,p)), 'calibrated_validation_brier':float(brier_score_loss(z,p)), 'calibrated_validation_best':t}
        print(name,results[name],flush=True)
    winner=min(results,key=lambda k:(results[k]['calibrated_validation_best']['total_cost_units'], k!='logistic_regression')); assert sha256_file(art/'pipeline.joblib')==digest
    save_json(met/'reviewer_diagnostics.json',{'scope':'Post-freeze challenger experiment: training-only 3-fold AP grid search and sigmoid calibration; validation-only threshold and metrics; no test scoring; no promotion','model_sha256':digest,'train_rows':len(train),'validation_rows':len(val),'cv_folds':3,'candidates':results,'validation_cost_preferred_challenger':winner,'promotion':'Not promoted: fresh prospective test required. Original test evidence remains fixed.'})
    fig,axes=plt.subplots(1,2,figsize=(9,2.65))
    for ax,col,label in zip(axes,['tenure','MonthlyCharges'],['Tenure (months)','Monthly charges']):
        bins=np.histogram_bin_edges(train[col].dropna(),bins=18)
        for cls,color in [('No','#416b94'),('Yes','#c76d32')]:
            ax.hist(train.loc[train.Churn.eq(cls),col],bins=bins,density=True,histtype='step',linewidth=2,color=color,label='Churn '+cls)
        ax.set(xlabel=label,ylabel='Density');ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(figs/'numeric_eda.png',dpi=260);plt.close(fig)
if __name__=='__main__':main()
