"""
Этический блок проекта AI Ethics Dashboard.

Реализует покрытие 4 ключевых этических рисков ИИ-систем
по теме «Этические аспекты использования ИИ в анализе больших данных»:
- privacy: src.ethics.privacy
- discrimination: см. src.ml.bias_detector
- opacity: см. src.ml.explainer
- accountability: src.ethics.audit

Интегральная оценка — src.ethics.risk_classifier.
"""

from src.ethics.audit import AuditLogger
from src.ethics.privacy import DifferentialPrivacyModel, apply_k_anonymity
from src.ethics.risk_classifier import EthicalRiskAssessor, RiskLevel

__all__ = [
    "AuditLogger",
    "DifferentialPrivacyModel",
    "apply_k_anonymity",
    "EthicalRiskAssessor",
    "RiskLevel",
]
