"""Интеграционные тесты эндпоинта /api/predict."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.mark.integration
def test_predict_without_model_returns_400(client):
    payload = {
        "age": 39,
        "workclass": "Private",
        "education": "Bachelors",
        "education_num": 13,
        "marital_status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital_gain": 0,
        "capital_loss": 0,
        "hours_per_week": 40,
        "native_country": "United-States",
    }
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 400


@pytest.mark.integration
def test_metrics_without_model_returns_400(client):
    r = client.get("/api/metrics")
    assert r.status_code == 400


@pytest.mark.integration
def test_bias_without_model_returns_400(client):
    r = client.get("/api/bias")
    assert r.status_code == 400
