"""Юнит-тесты MLflow tracking-обёрток."""

import os
import tempfile

import pytest

from src.mlops.tracking import (
    compute_dataset_hash,
    log_bias_metrics,
    log_privacy_metrics,
    log_run,
    setup_mlflow,
)


@pytest.mark.unit
def test_compute_dataset_hash_returns_16_chars(tmp_path):
    p = tmp_path / "test.csv"
    p.write_text("col1,col2\n1,2\n3,4\n")
    h = compute_dataset_hash(str(p))
    assert isinstance(h, str)
    assert len(h) == 16


@pytest.mark.unit
def test_compute_dataset_hash_deterministic(tmp_path):
    p = tmp_path / "test.csv"
    p.write_text("a,b\n1,2\n")
    h1 = compute_dataset_hash(str(p))
    h2 = compute_dataset_hash(str(p))
    assert h1 == h2


@pytest.mark.unit
def test_compute_dataset_hash_missing_file_returns_missing():
    h = compute_dataset_hash("/nonexistent/path/file.csv")
    assert h == "missing"


@pytest.mark.unit
def test_setup_mlflow_does_not_raise():
    # mlflow установлен — не должно падать
    setup_mlflow(experiment="unit_test_experiment")


@pytest.mark.unit
def test_log_run_context_manager_works():
    """log_run должен работать как контекст-менеджер даже без существующих метрик."""
    with log_run(run_name="unit_test_run") as run:
        # либо вернёт активный run, либо None если mlflow недоступен — оба валидны
        assert run is None or hasattr(run, "info")


@pytest.mark.unit
def test_log_bias_metrics_no_crash_without_mlflow_active():
    bias_report = {"sex": {"disparate_impact": 0.85, "demographic_parity_difference": 0.05}}
    # Не должно падать даже без активного run
    log_bias_metrics(bias_report)


@pytest.mark.unit
def test_log_privacy_metrics_no_crash():
    comparison = {
        "baseline": {"accuracy": 0.85, "f1": 0.70},
        "dp": {"accuracy": 0.82, "f1": 0.65, "epsilon": 1.0},
        "delta": {"accuracy_drop": 0.03, "f1_drop": 0.05},
    }
    log_privacy_metrics(comparison)
