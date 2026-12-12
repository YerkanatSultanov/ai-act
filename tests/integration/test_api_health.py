"""Интеграционные тесты health-эндпоинтов FastAPI."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.mark.integration
def test_root_endpoint(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "AI Ethics Dashboard API"
    assert "endpoints" in body


@pytest.mark.integration
def test_health_endpoint(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert "api" in body
    assert "database" in body
    assert "model_trained" in body


@pytest.mark.integration
def test_root_lists_ethics_endpoints(client):
    r = client.get("/")
    body = r.json()
    endpoints = " ".join(body["endpoints"])
    assert "/api/audit" in endpoints
    assert "/api/risk-score" in endpoints
    assert "/api/privacy/train-dp" in endpoints
