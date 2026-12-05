"""Feature drift prototype: frozen training-bin PSI, KS and categorical/validation alarms."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from .data_pipeline import NUMERIC,CATEGORICAL,load_dataset,save_json

EPS=1e-6

def psi_on_reference_bins(reference_proportions, current_values, frozen_cutoffs):
    values=np.asarray(current_values,dtype=float)
    values=values[np.isfinite(values)]
    if len(values)==0: return None
    edges=np.r_[-np.inf,np.asarray(frozen_cutoffs,dtype=float),np.inf]
    q=np.histogram(values,bins=edges)[0]/len(values)
    p=np.asarray(reference_proportions,dtype=float)
    if len(q)!=len(p):raise ValueError('Reference bin count mismatch')
    # Epsilon smooths both distributions without redefining bin boundaries.
    ps=(p+EPS)/(p.sum()+EPS*len(p))
    qs=(q+EPS)/(q.sum()+EPS*len(q))
    return float(np.sum((qs-ps)*np.log(qs/ps)))


def compute_drift(reference:dict,batch:pd.DataFrame,minimum_n:int=100):
    if len(batch)==0:raise ValueError('Empty monitoring window')
    result={'count':len(batch),'minimum_recommended_n':minimum_n,
      'low_sample_warning':len(batch)<minimum_n, 'numeric':{},'categorical':{},
      'alerts':[], 'analysis':'unlabelled input-distribution drift; NOT concept drift'}
    for c,ref in reference['numeric'].items():
        series=pd.to_numeric(batch[c],errors='coerce')
        observed=series.dropna().to_numpy(dtype=float)
        x=psi_on_reference_bins(ref['bin_proportions'],observed,ref['bin_edges'])
        ks=float(ks_2samp(ref['reference_sample'],observed).statistic) if len(observed) else None
        miss=float(series.isna().mean())
        result['numeric'][c]={'psi':x,'ks_statistic':ks,'missing_rate':miss,
                              'delta_missing_rate':miss-ref['missing_rate']}
        if x is not None and x>=.2:result['alerts'].append(f'{c}:PSI>=0.20')
        if ks is not None and ks>=.2:result['alerts'].append(f'{c}:KS>=0.20')
        if miss-ref['missing_rate']>=.05:result['alerts'].append(f'{c}:missing_rate+5pp')
    for c,ref in reference['categorical'].items():
        observed=batch[c].fillna('__MISSING__').astype(str)
        q=observed.value_counts(normalize=True).to_dict()
        p=ref['frequencies']
        cats=set(p)|set(q)
        tvd=.5*sum(abs(p.get(k,0)-q.get(k,0)) for k in cats)
        unseen=float(sum(v for k,v in q.items() if k not in p))
        miss=float(batch[c].isna().mean())
        result['categorical'][c]={'total_variation_distance':tvd,'unseen_category_rate':unseen,
                                  'missing_rate':miss,'delta_missing_rate':miss-ref['missing_rate']}
        if tvd>=.2:result['alerts'].append(f'{c}:TVD>=0.20')
        if unseen>=.05:result['alerts'].append(f'{c}:unseen>=5%')
    return result


def main():
    p=argparse.ArgumentParser(description='Unlabelled drift experiment on a supplied batch')
    p.add_argument('--reference',type=Path,default=Path('artifacts/drift_reference.json'))
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('reports/metrics/drift.json'))
    p.add_argument('--synthetic-demo',action='store_true')
    a=p.parse_args()
    reference=json.loads(a.reference.read_text())
    frame=load_dataset(a.csv,verify_ibm_hash=False) # caller-supplied monitoring batch, validation still applied
    result=compute_drift(reference,frame)
    result['source_kind']='SYNTHETIC_ALTERATION_NOT_LIVE_PRODUCTION' if a.synthetic_demo else 'USER_SUPPLIED_UNVERIFIED_BATCH'
    save_json(a.out,result)
    print(json.dumps({'count':result['count'],'alerts':result['alerts'],'low_sample_warning':result['low_sample_warning']},indent=2))
if __name__=='__main__':main()
