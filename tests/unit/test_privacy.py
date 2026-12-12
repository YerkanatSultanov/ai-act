"""Юнит-тесты privacy-модуля."""

import numpy as np
import pandas as pd
import pytest

from src.ethics.privacy import (
    DifferentialPrivacyModel,
    apply_k_anonymity,
    _interpret_dp_tradeoff,
)


@pytest.mark.unit
def test_dp_model_constructor_sets_epsilon():
    dp = DifferentialPrivacyModel(epsilon=0.5)
    assert dp.epsilon == 0.5
    assert dp._is_fit is False


@pytest.mark.unit
def test_dp_model_predict_before_fit_raises():
    dp = DifferentialPrivacyModel(epsilon=1.0)
    with pytest.raises(RuntimeError):
        dp.predict(pd.DataFrame({"x": [1, 2, 3]}))


@pytest.mark.unit
def test_apply_k_anonymity_returns_dataframe(sample_clean_df):
    out, achieved_k = apply_k_anonymity(sample_clean_df, k=5, quasi_identifiers=["age"])
    assert isinstance(out, pd.DataFrame)
    assert "age" in out.columns
    assert isinstance(achieved_k, int)


@pytest.mark.unit
def test_apply_k_anonymity_age_is_binned(sample_clean_df):
    out, _ = apply_k_anonymity(sample_clean_df, quasi_identifiers=["age"])
    # после биннинга age — строка вида "20-24"
    assert out["age"].astype(str).str.contains("-").all()


@pytest.mark.unit
def test_interpret_dp_tradeoff_strong_privacy():
    msg = _interpret_dp_tradeoff(0.3, 0.01)
    assert "очень высокая" in msg


@pytest.mark.unit
def test_interpret_dp_tradeoff_weak_privacy():
    msg = _interpret_dp_tradeoff(15.0, 0.01)
    assert "практически отсутствует" in msg


@pytest.mark.unit
@pytest.mark.slow
def test_dp_fit_and_evaluate_synthetic():
    pytest.importorskip("diffprivlib")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 1, size=(200, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] > 0.5).astype(int))
    dp = DifferentialPrivacyModel(epsilon=2.0, n_estimators=10, max_depth=3)
    dp.fit(X, y, bounds=(np.zeros(4), np.ones(4)))
    metrics = dp.evaluate(X, y)
    assert "accuracy" in metrics
    assert metrics["epsilon"] == 2.0
