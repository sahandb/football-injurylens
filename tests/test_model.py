import numpy as np
import pytest
from fastapi.testclient import TestClient

import predict
from train import choose_threshold


@pytest.fixture
def client(trained, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained[1]))
    predict.load_model.cache_clear()
    yield TestClient(predict.app)
    predict.load_model.cache_clear()


REQUEST = {"injury": "Cruciate ligament tear", "position": "Forward", "age": 25}


def test_threshold_separates_clear_cases():
    assert choose_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 0.8


def test_training_learns_from_the_diagnosis(trained):
    report, _ = trained
    assert report["selected"].startswith("history_and_diagnosis/")
    assert report["test"]["roc_auc"] > 0.8


def test_ping(client):
    assert client.get("/ping").json() == {"status": "ok"}


def test_serious_diagnosis_scores_higher(client):
    serious = client.post("/predict", json=REQUEST).json()
    minor = client.post("/predict", json=REQUEST | {"injury": "Knock"}).json()
    assert serious["probability_severe"] > minor["probability_severe"]
    assert serious["flagged"] and not minor["flagged"]


def test_unknown_diagnosis_still_works(client):
    assert client.post("/predict", json=REQUEST | {"injury": "Never seen"}).status_code == 200


def test_bad_input_is_rejected(client):
    assert client.post("/predict", json=REQUEST | {"age": -3}).status_code == 422
