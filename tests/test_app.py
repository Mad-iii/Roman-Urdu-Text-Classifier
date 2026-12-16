import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from common import L2I, LABELS
from tfidf import build


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    tr = pd.read_csv("data/train.csv", keep_default_na=False).sample(1500, random_state=0)
    model = build("char_lr").fit(tr.text, tr.label.map(L2I))
    path = tmp_path_factory.mktemp("m") / "tfidf.joblib"
    joblib.dump({"model": model, "labels": LABELS, "config": "char_lr"}, path)
    return path


@pytest.fixture()
def client(model_path, monkeypatch):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    from app import app
    with TestClient(app) as c:
        yield c


def test_health_names_the_backend(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["backend"] == "tfidf:char_lr"


def test_predict_batch_keeps_order_and_valid_labels(client):
    texts = ["Bohat acha hai, shukriya", "Bakwas service, paisay zaya", "Kal meeting hai"]
    preds = client.post("/predict", json={"texts": texts}).json()["predictions"]
    assert len(preds) == 3
    assert all(p["label"] in LABELS and 0 < p["confidence"] <= 1 for p in preds)
    single = client.post("/predict", json={"texts": [texts[1]]}).json()["predictions"][0]
    assert single == preds[1]


@pytest.mark.parametrize("body", [
    {"texts": []},
    {"texts": [""]},
    {"texts": ["   "]},
    {"texts": ["x"] * 65},
    {"texts": ["x" * 2001]},
    {"texts": "not a list"},
    {},
])
def test_bad_requests_are_rejected(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_startup_fails_clearly_without_a_model(monkeypatch, tmp_path):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    from app import app
    with pytest.raises(RuntimeError, match="train_baseline"):
        with TestClient(app):
            pass
