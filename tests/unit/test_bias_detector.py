"""Юнит-тесты BiasDetector."""

import numpy as np
import pandas as pd
import pytest

from src.ml.bias_detector import BiasDetector


@pytest.mark.unit
def test_disparate_impact_on_biased_predictions(biased_predictions):
    bp = biased_predictions
    detector = BiasDetector(bp["y_true"], bp["y_pred"], bp["sensitive"])
    di = detector.compute_disparate_impact("sex")
    # На сильно искажённых предсказаниях DI должен быть < 1
    assert di["disparate_impact"] < 1.0
    assert "is_fair" in di
    assert "interpretation" in di


@pytest.mark.unit
def test_disparate_impact_keys():
    y = np.array([1, 0, 1, 0, 1, 0])
    sensitive = pd.DataFrame({"sex": ["Male", "Male", "Female", "Female", "Male", "Female"]})
    detector = BiasDetector(y, y, sensitive)
    di = detector.compute_disparate_impact("sex")
    for k in ("group_positive_rates", "disparate_impact", "is_fair", "interpretation"):
        assert k in di


@pytest.mark.unit
def test_compute_fairness_metrics_returns_expected_keys(biased_predictions):
    bp = biased_predictions
    detector = BiasDetector(bp["y_true"], bp["y_pred"], bp["sensitive"])
    metrics = detector.compute_fairness_metrics("sex")
    expected = [
        "accuracy_by_group",
        "selection_rate_by_group",
        "demographic_parity_difference",
        "demographic_parity_ratio",
        "equalized_odds_difference",
        "is_dp_fair",
        "is_eo_fair",
    ]
    for key in expected:
        assert key in metrics


@pytest.mark.unit
def test_full_bias_report_structure(biased_predictions):
    bp = biased_predictions
    detector = BiasDetector(bp["y_true"], bp["y_pred"], bp["sensitive"])
    report = detector.full_bias_report()
    assert "sex" in report
    assert "race" in report
