"""Real loopback HTTP closed-loop load and robustness experiment; no production SLO claim."""
import argparse,csv,platform,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx
import numpy as np
from serving.benchmark import EXAMPLE
from src.data_pipeline import save_json

def run_load(url,clients,n=200,warmup=12):
    if clients<1 or n<100 or n%clients: raise ValueError('n >=100 and divisible by clients')
    with httpx.Client(timeout=30) as c:
        for _ in range(warmup): c.post(url,json=EXAMPLE).raise_for_status()
    def worker(i):
        rows=[]
        with httpx.Client(timeout=30) as c:
            for j in range(n//clients):
                start=time.perf_counter_ns(); version=None; valid=False
                try:
                    resp=c.post(url,json=EXAMPLE); status=resp.status_code
                    if status==200:
                        body=resp.json(); version=body['model_version']; valid=not body.get('fallback',False) and 0<=body['risk_score']<=1 and body['churn_prediction']==(body['risk_score']>=body['threshold'])
                except Exception as exc: status=type(exc).__name__
                rows.append({'clients':clients,'worker':i,'request':j,'latency_ms':(time.perf_counter_ns()-start)/1e6,'status':status,'success':valid,'model_version':version})
        return rows
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as pool: rows=[r for group in pool.map(worker,range(clients)) for r in group]
    duration=time.perf_counter()-start; success=sum(r['success'] for r in rows); q=np.percentile([r['latency_ms'] for r in rows],[50,95,99])
    return {'clients':clients,'requests':n,'warmup':warmup,'success':success,'failures':n-success,'p50_ms':float(q[0]),'p95_ms':float(q[1]),'p99_ms':float(q[2]),'duration_seconds':duration,'successful_rps':success/duration,'model_versions_seen':sorted({r['model_version'] for r in rows if r['success']})},rows

def run_stress(url,n=20):
    cases=[('valid',EXAMPLE,200),('missing_totalcharges',{k:v for k,v in EXAMPLE.items() if k!='TotalCharges'},200),('unseen_contract',{**EXAMPLE,'Contract':'New-plan'},200),('valid_upper_bound',{**EXAMPLE,'tenure':150,'MonthlyCharges':10000.},200),('invalid_outlier',{**EXAMPLE,'MonthlyCharges':10001.},422),('missing_tenure',{k:v for k,v in EXAMPLE.items() if k!='tenure'},422)]
    results=[]
    with httpx.Client(timeout=30) as c:
        for name,payload,expected in cases:
            statuses=[]; scores=[]
            for _ in range(n):
                r=c.post(url,json=payload); statuses.append(r.status_code)
                if r.status_code==200: scores.append(r.json()['risk_score'])
            results.append({'scenario':name,'expected_status':expected,'requests':n,'matching_status':statuses.count(expected),'statuses':{str(s):statuses.count(s) for s in set(statuses)},'mean_score':float(np.mean(scores)) if scores else None})
    return results

def main():
    p=argparse.ArgumentParser(); p.add_argument('--url',default='http://127.0.0.1:8000/predict'); p.add_argument('--out',type=Path,default=Path('reports/metrics')); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    summaries=[]; rows=[]
    for c in [1,5,10,20]:
        s,r=run_load(a.url,c); summaries.append(s); rows+=r; print(s,flush=True)
    stress=run_stress(a.url); print(stress,flush=True)
    save_json(a.out/'load_benchmark.json',{'kind':'closed-loop local single server; independent persistent client per worker; elapsed includes client setup; one warmup per configuration; identical payload; no production SLO','url':a.url,'platform':platform.platform(),'python':platform.python_version(),'configurations':summaries,'stress':stress})
    with (a.out/'load_benchmark_raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    assert all(s['failures']==0 for s in summaries) and all(s['matching_status']==s['requests'] for s in stress)
if __name__=='__main__':main()
