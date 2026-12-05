"""Local 20-client worker comparison; RSS sum counts shared pages repeatedly."""
import argparse, json, os, platform, subprocess, sys, threading, time
from pathlib import Path
import httpx
import psutil
from serving.load_benchmark import run_load
from src.data_pipeline import save_json


def profile(workers, port):
    url=f'http://127.0.0.1:{port}'
    with open(os.devnull,'w') as sink:
        p=subprocess.Popen([sys.executable,'-m','uvicorn','serving.app:app','--host','127.0.0.1','--port',str(port),'--workers',str(workers)],stdout=sink,stderr=sink)
        stop=threading.Event(); samples=[]; thread=None
        try:
            for _ in range(240):
                if p.poll() is not None: raise RuntimeError('Server exited')
                try:
                    if httpx.get(url+'/health',timeout=1).status_code==200: break
                except httpx.HTTPError: pass
                time.sleep(.25)
            else: raise RuntimeError('Server not ready')
            root=psutil.Process(p.pid)
            def sample():
                seen={}
                while not stop.is_set():
                    cpu=0.; rss=0
                    for proc in [root,*root.children(recursive=True)]:
                        try:
                            if proc.pid not in seen: seen[proc.pid]=proc
                            q=seen[proc.pid]; cpu+=q.cpu_percent(None); rss+=q.memory_info().rss
                        except psutil.Error: pass
                    samples.append({'elapsed_seconds':time.monotonic()-start,'cpu_percent_one_core':cpu,'rss_mib':rss/1048576})
                    stop.wait(.1)
            start=time.monotonic(); thread=threading.Thread(target=sample); thread.start()
            summary,rows=run_load(url+'/predict',20,n=200,warmup=12)
            stop.set(); thread.join(); active=samples[1:] or samples
            assert summary['failures']==0
            return {'workers':workers,**summary,'mean_cpu_percent_one_core':sum(x['cpu_percent_one_core'] for x in active)/len(active),'peak_rss_mib':max(x['rss_mib'] for x in active),'samples':samples,'requests_raw':rows}
        finally:
            stop.set()
            if thread: thread.join()
            try:
                children=psutil.Process(p.pid).children(recursive=True)
            except psutil.Error: children=[]
            p.terminate()
            try: p.wait(10)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
            for child in children:
                try: child.terminate()
                except psutil.Error: pass


def main():
    a=argparse.ArgumentParser(); a.add_argument('--port',type=int,default=8769); a.add_argument('--out',type=Path,default=Path('reports/metrics/worker_profile.json')); args=a.parse_args()
    runs=[profile(w,args.port) for w in (1,2)]
    save_json(args.out,{'platform':platform.platform(),'logical_cpus':os.cpu_count(),'sampling_interval_seconds':0.1,'scope':'server parent and descendants; warmup and measured request phase incl. client setup; CPU percent per logical core; RSS sum may double-count shared pages; first CPU sample excluded','runs':runs})
    print([{k:v for k,v in r.items() if k not in ('samples','requests_raw')} for r in runs])
if __name__=='__main__': main()
