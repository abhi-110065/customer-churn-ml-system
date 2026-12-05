"""Post-freeze training/validation diagnostics; never tunes or re-evaluates test."""
import hashlib,json
from pathlib import Path
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,brier_score_loss,precision_recall_curve
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from src.data_pipeline import FEATURES,load_dataset,stratified_split,sha256_file,save_json
from src.evaluate import choose_threshold,decision_cost,calc_metrics

def recall_at_precision(y,p,minimum):
    precision,recall,thresholds=precision_recall_curve(y,p)
    eligible=np.flatnonzero(precision[:-1]>=minimum)
    if not len(eligible): return {'minimum_precision':minimum,'recall':None,'precision':None,'threshold':None}
    i=max(eligible,key=lambda j:(recall[j],precision[j]))
    return {'minimum_precision':minimum,'recall':float(recall[i]),'precision':float(precision[i]),'threshold':float(thresholds[i])}

def main():
    a=Path('artifacts'); m=Path('reports/metrics'); f=Path('reports/figures')
    meta=json.loads((a/'metadata.json').read_text()); ev=json.loads((m/'evaluation.json').read_text()); manifest=json.loads((m/'split_manifest.json').read_text())
    assert sha256_file(a/'pipeline.joblib')==meta['model_sha256']
    df=load_dataset(Path('data/raw/Telco-Customer-Churn.csv')); idx=stratified_split(df,meta['random_seed'])
    for k,ii in idx.items():
        assert hashlib.sha256('\n'.join(sorted(df.iloc[ii].customerID)).encode()).hexdigest()==manifest[k]['id_sha256']
    tr=df.iloc[idx['train']]; val=df.iloc[idx['val']]; X=val[FEATURES]; y=val.Churn.eq('Yes').astype(int).to_numpy()
    pipe=joblib.load(a/'pipeline.joblib'); p=pipe.predict_proba(X)[:,1]; t=meta['decision_threshold']
    assert np.isclose(average_precision_score(y,p),ev['validation_metrics_at_0_5'][meta['selected_model']]['average_precision'])
    rates={}
    for c in ['Contract','InternetService','PaymentMethod']:
        g=tr.groupby(c).Churn.agg(n='size',positive=lambda s:int(s.eq('Yes').sum())); g['rate']=g.positive/g.n
        rates[c]=[{'category':str(k),'n':int(r.n),'churn_rate':float(r.rate)} for k,r in g.iterrows()]
    costs=[]
    for fn in [1,2,3,5,10]:
        best,_=choose_threshold(y,p,cost_fn=fn)
        costs.append({'fn_cost':fn,'fixed_cost':decision_cost(y,p,t,cost_fn=fn),'best_grid_threshold':best['threshold'],'best_grid_cost':best['total_cost_units'],'constant_cost':int(min((y==0).sum(),fn*y.sum()))})
    frac,mean=calibration_curve(y,p,n_bins=8,strategy='quantile')
    importance=permutation_importance(pipe,X,y,scoring='average_precision',n_repeats=5,random_state=42,n_jobs=1)
    imp=sorted([{'feature':c,'ap_decrease_mean':float(mu),'ap_decrease_sd':float(sd)} for c,mu,sd in zip(FEATURES,importance.importances_mean,importance.importances_std)],key=lambda x:-x['ap_decrease_mean'])
    rng=np.random.default_rng(42); boot=[]
    for _ in range(500):
        k=rng.integers(0,len(y),len(y)); boot.append(average_precision_score(y[k],p[k]))
    r={'model_version':meta['model_version'],'model_sha256':meta['model_sha256'],'source':meta['data_source'],'scope':'Training EDA and validation diagnostics only; no test scoring or tuning; frozen artifact unchanged','train_rows':len(tr),'validation_rows':len(val),'validation_fixed_threshold':calc_metrics(y,p,t),'recall_at_precision':[recall_at_precision(y,p,x) for x in [.5,.6,.7,.8]],'cost_sensitivity':costs,'calibration':{'brier_score':float(brier_score_loss(y,p)),'constant_train_prior_brier':float(brier_score_loss(y,np.full(len(y),tr.Churn.eq('Yes').mean()))),'mean_predicted':mean.tolist(),'fraction_positive':frac.tolist()},'validation_ap_bootstrap_95_percentile_ci':np.percentile(boot,[2.5,97.5]).tolist(),'permutation_importance':imp,'train_churn_by_category':rates}
    save_json(m/'extended_evaluation.json',r)
    fig,ax=plt.subplots(1,2,figsize=(9,3.6)); z=rates['Contract']; ax[0].bar([x['category'] for x in z],[100*x['churn_rate'] for x in z]); ax[0].set_ylabel('Observed churn (%)'); ax[0].set_title('Training: contract type'); ax[0].tick_params(axis='x',rotation=15)
    ax[1].plot([0,1],[0,1],'--',label='Ideal'); ax[1].plot(mean,frac,'o-',label='Forest'); ax[1].set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted score',ylabel='Observed positive fraction',title='Validation: reliability'); ax[1].legend(); fig.tight_layout(); fig.savefig(f/'eda_calibration.png',dpi=170); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(9,3.8)); top=imp[:6][::-1]; ax[0].barh([x['feature'] for x in top],[x['ap_decrease_mean'] for x in top],xerr=[x['ap_decrease_sd'] for x in top]); ax[0].set_xlabel('AP decrease (mean ± SD)'); ax[0].set_title('Validation permutation importance'); ax[1].plot([x['fn_cost'] for x in costs],[x['fixed_cost'] for x in costs],'o-',label=f'Frozen t={t:.2f}'); ax[1].plot([x['fn_cost'] for x in costs],[x['best_grid_cost'] for x in costs],'s--',label='Validation grid optimum'); ax[1].plot([x['fn_cost'] for x in costs],[x['constant_cost'] for x in costs],':',label='Best constant'); ax[1].set(xlabel='FN cost (FP=1)',ylabel='Validation loss units',title='Illustrative cost sensitivity'); ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(f/'importance_cost.png',dpi=170); plt.close(fig)
    print(json.dumps({k:r[k] for k in ['validation_fixed_threshold','recall_at_precision','calibration','cost_sensitivity','validation_ap_bootstrap_95_percentile_ci']},indent=2))
if __name__=='__main__':main()
