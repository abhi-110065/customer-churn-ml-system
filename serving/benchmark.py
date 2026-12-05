"""Real HTTP sequential single-client benchmark; does not claim concurrent-load SLOs."""
import argparse, csv, importlib.metadata, json, platform, statistics, time
from pathlib import Path
import httpx
import numpy as np
from src.data_pipeline import save_json

EXAMPLE = {
  'SeniorCitizen':0,'tenure':12,'MonthlyCharges':70.5,'TotalCharges':846.,
  'gender':'Female','Partner':'Yes','Dependents':'No','PhoneService':'Yes',
  'MultipleLines':'No','InternetService':'Fiber optic','OnlineSecurity':'No',
  'OnlineBackup':'Yes','DeviceProtection':'No','TechSupport':'No',
  'StreamingTV':'Yes','StreamingMovies':'Yes','Contract':'Month-to-month',
  'PaperlessBilling':'Yes','PaymentMethod':'Electronic check'
}

def benchmark(url:str, n:int=120, warmup:int=10, out:Path=Path('reports/metrics'), timeout:float=10., payload=None):
    if n<100: raise ValueError('At least 100 measured requests required')
    if warmup<0: raise ValueError('warmup cannot be negative')
    out.mkdir(parents=True,exist_ok=True)
    times=[]; ok=0; failures=[]; versions=set()
    with httpx.Client(timeout=timeout) as client:
        for i in range(warmup):
            r=client.post(url,json=payload or EXAMPLE)
            if r.status_code!=200: raise RuntimeError(f'Warmup failed: {r.status_code}: {r.text[:200]}')
        start=time.perf_counter_ns()
        for i in range(n):
            t0=time.perf_counter_ns()
            try:
                r=client.post(url,json=payload or EXAMPLE)
                status=r.status_code
                body=r.json() if status==200 else {}
                successful=(status==200 and 'risk_score' in body and 'model_version' in body and not body.get('fallback',False))
                if successful: versions.add(body['model_version'])
            except Exception as exc:
                status='exception:'+type(exc).__name__
                successful=False
            elapsed=(time.perf_counter_ns()-t0)/1e6
            times.append({'index':i,'latency_ms':elapsed,'status':status,'success':successful})
            ok+=int(successful)
            if not successful: failures.append({'index':i,'status':status})
        duration=(time.perf_counter_ns()-start)/1e9
    lat=np.array([r['latency_ms'] for r in times])
    summary={'kind':'sequential_single_client_HTTP_no_concurrency',
      'warmup_requests':warmup,'total_requests':n,'successful_requests':ok,
      'failed_requests':n-ok,'latency_p50_ms':float(np.percentile(lat,50)),
      'latency_p95_ms':float(np.percentile(lat,95)),
      'latency_p99_ms':float(np.percentile(lat,99)),
      'latency_mean_ms':float(lat.mean()),'benchmark_duration_seconds':duration,
      'requests_per_second':float(n/duration),'url':url,'clock':'time.perf_counter_ns',
      'platform':platform.platform(),'cpu':platform.processor() or 'not reported',
      'python':platform.python_version(),
      'packages':{p:importlib.metadata.version(p) for p in ['fastapi','httpx','scikit-learn','numpy','pandas']},
      'configuration':{'requests':n,'warmup':warmup,'timeout_sec':timeout},
      'model_versions_seen':sorted(versions), 'failed_detail':failures}
    with open(out/'benchmark_raw.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['index','latency_ms','status','success']);w.writeheader();w.writerows(times)
    save_json(out/'benchmark_summary.json',summary)
    print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--url',default='http://127.0.0.1:8000/predict')
    p.add_argument('--requests',type=int,default=120)
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--out',type=Path,default=Path('reports/metrics'))
    a=p.parse_args();benchmark(a.url,a.requests,a.warmup,a.out)
