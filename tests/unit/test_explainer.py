"""Юнит-тесты ModelExplainer."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.ml.explainer import ModelExplainer


@pytest.fixture
def trained_rf_with_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 1, size=(120, 5)), columns=list("abcde"))
    y = pd.Series((X["a"] + X["b"] > 1.0).astype(int))
    rf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0)
    rf.fit(X, y)
    return rf, X, X.iloc[:30].copy()


@pytest.mark.unit
def test_explainer_init_sets_feature_names(trained_rf_with_data):
    rf, X_train, X_test = trained_rf_with_data
    ex = ModelExplainer(rf, X_train, X_test)
    assert ex.feature_names == list("abcde")


@pytest.mark.unit
def test_explainer_init_with_custom_names(trained_rf_with_data):
    rf, X_train, X_test = trained_rf_with_data
    ex = ModelExplainer(rf, X_train, X_test, feature_names=["x1", "x2", "x3", "x4", "x5"])
    assert ex.feature_names == ["x1", "x2", "x3", "x4", "x5"]


@pytest.mark.unit
def test_compute_shap_values_returns_shape(trained_rf_with_data):
    rf, X_train, X_test = trained_rf_with_data
    ex = ModelExplainer(rf, X_train, X_test)
    shap_values, X_sample = ex.compute_shap_values(sample_size=20)
    assert shap_values is not None
    assert len(X_sample) == 20
    assert ex.shap_values is not None


@pytest.mark.unit
def test_compute_shap_values_uses_full_test_when_smaller(trained_rf_with_data):
    rf, X_train, _ = trained_rf_with_data
    X_test_small = X_train.iloc[:10].copy()
    ex = ModelExplainer(rf, X_train, X_test_small)
    _, X_sample = ex.compute_shap_values(sample_size=100)
    # Когда sample_size > len(X_test), берётся весь X_test
    assert len(X_sample) == 10


@pytest.mark.unit
def test_get_feature_importance_before_compute_raises(trained_rf_with_data):
    rf, X_train, X_test = trained_rf_with_data
    ex = ModelExplainer(rf, X_train, X_test)
    with pytest.raises(ValueError):
        ex.get_feature_importance()


@pytest.mark.unit
def test_get_feature_importance_after_compute(trained_rf_with_data):
    """get_feature_importance должен работать с shap 0.44+ (3D массив)."""
    rf, X_train, X_test = trained_rf_with_data
    ex = ModelExplainer(rf, X_train, X_test)
    ex.compute_shap_values(sample_size=15)
    importance = ex.get_feature_importance()
    assert len(importance) == 5
    assert "feature" in importance.columns
    assert "mean_shap_value" in importance.columns
    # Топ-1 признак должен иметь ненулевую важность
    assert importance["mean_shap_value"].iloc[0] > 0


@pytest.mark.unit
def test_get_sensitive_feature_impact(trained_rf_with_data):
    """get_sensitive_feature_impact должен находить атрибут 'a'."""
    rf, X_train, X_test = trained_rf_with_data
    ex = ModelExplainer(rf, X_train, X_test)
    ex.compute_shap_values(sample_size=15)
    impact = ex.get_sensitive_feature_impact(["a", "b"])
    # Атрибуты a и b задают целевую переменную => они должны быть найдены
    assert "a" in impact or "b" in impact
