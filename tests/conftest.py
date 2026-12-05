import json
from pathlib import Path
import pytest
from scripts.generate_synthetic_fixture import make_fixture
from serving.benchmark import EXAMPLE
from src.train import train

@pytest.fixture(scope='session')
def prepared(tmp_path_factory):
    root=tmp_path_factory.mktemp('prepared')
    path=root/'SYNTHETIC_DEMO_NOT_IBM.csv'
    make_fixture(n=300,seed=17).to_csv(path,index=False)
    train(path,root/'artifacts',root/'reports'/'metrics',demo_synthetic=True)
    return root

@pytest.fixture
def valid_payload():
    return EXAMPLE.copy()
