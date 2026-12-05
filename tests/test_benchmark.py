import json
import httpx
import pytest
from serving import benchmark as benchmark_module


def test_benchmark_requires_100_requests(tmp_path):
    with pytest.raises(ValueError,match='100'):
        benchmark_module.benchmark('http://127.0.0.1:8000/predict',99,0,tmp_path)


def test_benchmark_real_request_loop_with_mocked_transport(tmp_path,monkeypatch):
    actual_client=httpx.Client
    transport=httpx.MockTransport(lambda request: httpx.Response(200,json={'churn_probability':.32,'model_version':'mock'}))
    monkeypatch.setattr(benchmark_module.httpx,'Client',lambda **kwargs:actual_client(transport=transport,**kwargs))
    summary=benchmark_module.benchmark('http://test/predict',100,5,tmp_path)
    assert summary['total_requests']==100
    assert summary['successful_requests']==100
    assert summary['failed_requests']==0
    assert summary['latency_p50_ms']<=summary['latency_p95_ms']<=summary['latency_p99_ms']
    assert len((tmp_path/'benchmark_raw.csv').read_text().splitlines())==101
    saved=json.loads((tmp_path/'benchmark_summary.json').read_text())
    assert saved['requests_per_second']>0
