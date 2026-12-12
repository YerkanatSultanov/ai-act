"""Юнит-тесты EthicalRiskAssessor — авторской классификации рисков."""

import pytest

from src.ethics.risk_classifier import EthicalRiskAssessor, RiskLevel


@pytest.mark.unit
def test_no_dp_no_audit_no_explainer_yields_high_risk():
    assessor = EthicalRiskAssessor()
    result = assessor.assess(
        bias_report=None,
        sensitive_shap_share=None,
        dp_enabled=False,
        dp_epsilon=None,
        audit_log_count=0,
        explainer_used=False,
    )
    assert result.overall_score >= 50.0
    assert result.overall_level in (RiskLevel.HIGH, RiskLevel.UNACCEPTABLE)


@pytest.mark.unit
def test_full_compliance_yields_low_risk():
    bias_report = {
        "sex": {
            "disparate_impact": 0.95,
            "demographic_parity_difference": 0.02,
            "equalized_odds_difference": 0.03,
        }
    }
    assessor = EthicalRiskAssessor()
    result = assessor.assess(
        bias_report=bias_report,
        sensitive_shap_share=0.03,
        dp_enabled=True,
        dp_epsilon=0.5,
        audit_log_count=500,
        explainer_used=True,
    )
    assert result.overall_score < 25.0
    assert result.overall_level == RiskLevel.MINIMAL


@pytest.mark.unit
def test_severe_discrimination_dominates():
    bias_report = {
        "sex": {
            "disparate_impact": 0.35,
            "demographic_parity_difference": 0.45,
            "equalized_odds_difference": 0.50,
        }
    }
    assessor = EthicalRiskAssessor()
    result = assessor.assess(
        bias_report=bias_report,
        sensitive_shap_share=0.04,
        dp_enabled=True,
        dp_epsilon=0.5,
        audit_log_count=500,
        explainer_used=True,
    )
    assert result.discrimination.score >= 50.0
    assert result.overall_score > 25.0


@pytest.mark.unit
def test_eu_ai_act_class_string_present():
    assessor = EthicalRiskAssessor()
    result = assessor.assess(
        bias_report={"sex": {"disparate_impact": 0.9}},
        sensitive_shap_share=0.05,
        dp_enabled=True,
        dp_epsilon=1.0,
        audit_log_count=200,
        explainer_used=True,
    )
    assert "EU AI Act" in result.eu_ai_act_class


@pytest.mark.unit
def test_recommendations_present_for_each_risk():
    assessor = EthicalRiskAssessor()
    result = assessor.assess(
        bias_report=None,
        sensitive_shap_share=None,
        dp_enabled=False,
        audit_log_count=0,
        explainer_used=False,
    )
    for risk in (result.privacy, result.discrimination, result.opacity, result.accountability):
        assert isinstance(risk.recommendations, list)
        assert len(risk.recommendations) > 0
