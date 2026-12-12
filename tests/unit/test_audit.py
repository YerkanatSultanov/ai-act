"""Юнит-тесты для AuditLogger — без реальной БД (через мок engine)."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.ethics.audit import AuditLogger, _hash_input


@pytest.mark.unit
def test_hash_input_deterministic():
    payload = {"age": 39, "sex": "Male"}
    h1 = _hash_input(payload)
    h2 = _hash_input(payload)
    assert h1 == h2
    assert len(h1) == 64  # sha256


@pytest.mark.unit
def test_hash_input_order_independent():
    a = {"age": 39, "sex": "Male"}
    b = {"sex": "Male", "age": 39}
    assert _hash_input(a) == _hash_input(b)


@pytest.mark.unit
def test_hash_input_different_payloads_differ():
    h1 = _hash_input({"age": 39})
    h2 = _hash_input({"age": 40})
    assert h1 != h2


@pytest.mark.unit
def test_audit_logger_init_default_url():
    logger = AuditLogger()
    assert isinstance(logger.db_url, str)
    assert "postgresql" in logger.db_url


@pytest.mark.unit
def test_audit_logger_log_prediction_returns_hash():
    """Если БД недоступна — log_prediction просто warning-ит, но возвращает хэш."""
    logger = AuditLogger(db_url="postgresql://invalid:5432/nope")
    h = logger.log_prediction(
        endpoint="/api/test",
        input_data={"x": 1},
        prediction=1,
        probability=0.5,
        sensitive_attrs={"sex": "Male"},
        model_version="v1",
    )
    assert isinstance(h, str)
    assert len(h) == 64


@pytest.mark.unit
def test_audit_logger_count_returns_zero_on_failure():
    logger = AuditLogger(db_url="postgresql://invalid:5432/nope")
    assert logger.count() == 0
