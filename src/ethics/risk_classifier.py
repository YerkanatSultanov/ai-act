"""
Авторская классификация рисков ИИ-системы — ядро проекта AI Ethics Dashboard.

Тема: «Этические аспекты использования ИИ в анализе больших данных».

Классификация рисков:
    1. Privacy risk          — риск нарушения приватности
    2. Discrimination risk   — риск алгоритмической дискриминации
    3. Opacity risk          — риск непрозрачности решений
    4. Accountability risk   — риск отсутствия подотчётности

Каждый риск оценивается баллом 0-100 (выше — хуже).
Интегральный риск-скор = взвешенное среднее.
По интегральному скору присваивается уровень EU AI Act.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class RiskLevel(str, Enum):
    """Уровни риска по EU AI Act (Article 6)."""

    MINIMAL = "minimal"            # 0-25
    LIMITED = "limited"            # 25-50
    HIGH = "high"                  # 50-75
    UNACCEPTABLE = "unacceptable"  # 75-100


def _level_from_score(score: float) -> RiskLevel:
    if score < 25:
        return RiskLevel.MINIMAL
    if score < 50:
        return RiskLevel.LIMITED
    if score < 75:
        return RiskLevel.HIGH
    return RiskLevel.UNACCEPTABLE


@dataclass
class RiskScore:
    """Результат оценки одного из 4 рисков."""

    name: str
    score: float                 # 0-100 (выше = риск выше)
    level: RiskLevel
    rationale: str
    recommendations: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "score": round(self.score, 2),
            "level": self.level.value,
            "rationale": self.rationale,
            "recommendations": self.recommendations,
        }


@dataclass
class OverallAssessment:
    """Интегральная оценка системы."""

    privacy: RiskScore
    discrimination: RiskScore
    opacity: RiskScore
    accountability: RiskScore
    overall_score: float
    overall_level: RiskLevel
    eu_ai_act_class: str
    summary: str

    def to_dict(self) -> dict:
        return {
            "privacy": self.privacy.to_dict(),
            "discrimination": self.discrimination.to_dict(),
            "opacity": self.opacity.to_dict(),
            "accountability": self.accountability.to_dict(),
            "overall_score": round(self.overall_score, 2),
            "overall_level": self.overall_level.value,
            "eu_ai_act_class": self.eu_ai_act_class,
            "summary": self.summary,
        }


class EthicalRiskAssessor:
    """
    Применяет авторскую классификацию рисков к ML-системе.

    Использование:
        assessor = EthicalRiskAssessor()
        assessment = assessor.assess(
            bias_report=bias_report,                    # из BiasDetector
            sensitive_shap_share=0.12,                  # доля важности sens. атрибутов
            dp_enabled=True,
            dp_epsilon=1.0,
            audit_log_count=1500,
            explainer_used=True,
        )
        print(assessment.to_dict())
    """

    # Веса категорий в общем скоре
    WEIGHTS = {
        "privacy": 0.25,
        "discrimination": 0.30,
        "opacity": 0.20,
        "accountability": 0.25,
    }

    def assess(
        self,
        bias_report: Optional[dict] = None,
        sensitive_shap_share: Optional[float] = None,
        dp_enabled: bool = False,
        dp_epsilon: Optional[float] = None,
        audit_log_count: int = 0,
        explainer_used: bool = False,
    ) -> OverallAssessment:
        privacy = self._assess_privacy(dp_enabled, dp_epsilon)
        discrimination = self._assess_discrimination(bias_report)
        opacity = self._assess_opacity(explainer_used, sensitive_shap_share)
        accountability = self._assess_accountability(audit_log_count)

        overall_score = (
            privacy.score * self.WEIGHTS["privacy"]
            + discrimination.score * self.WEIGHTS["discrimination"]
            + opacity.score * self.WEIGHTS["opacity"]
            + accountability.score * self.WEIGHTS["accountability"]
        )
        overall_level = _level_from_score(overall_score)

        return OverallAssessment(
            privacy=privacy,
            discrimination=discrimination,
            opacity=opacity,
            accountability=accountability,
            overall_score=overall_score,
            overall_level=overall_level,
            eu_ai_act_class=_eu_class(overall_level),
            summary=_summarize(overall_level, overall_score),
        )

    # ----- частные оценки -----

    def _assess_privacy(
        self, dp_enabled: bool, dp_epsilon: Optional[float]
    ) -> RiskScore:
        if not dp_enabled:
            return RiskScore(
                name="privacy",
                score=70.0,
                level=RiskLevel.HIGH,
                rationale=(
                    "Differential Privacy не используется. Модель обучена на сырых данных, "
                    "что создаёт риск утечки информации о субъектах через атаки membership inference."
                ),
                recommendations=[
                    "Включить обучение в DP-режиме (POST /api/privacy/train-dp)",
                    "Применить k-anonymity на этапе очистки",
                    "Не публиковать модель без проверки приватности",
                ],
            )

        eps = float(dp_epsilon if dp_epsilon is not None else 10.0)
        if eps <= 1.0:
            score = 15.0
            rationale = f"DP включён с сильной приватностью (ε={eps:.2f} ≤ 1.0)."
            recs = ["Поддерживать ε ≤ 1.0 при production-обучении"]
        elif eps <= 3.0:
            score = 35.0
            rationale = f"DP включён со средней приватностью (ε={eps:.2f})."
            recs = ["Рассмотреть снижение ε для усиления гарантий"]
        elif eps <= 10.0:
            score = 55.0
            rationale = f"DP включён со слабой приватностью (ε={eps:.2f})."
            recs = ["Текущий ε обеспечивает лишь формальную приватность"]
        else:
            score = 75.0
            rationale = f"DP формально включён, но ε={eps:.2f} слишком велик для реальных гарантий."
            recs = ["Снизить ε до ≤ 3.0"]

        return RiskScore(
            name="privacy",
            score=score,
            level=_level_from_score(score),
            rationale=rationale,
            recommendations=recs,
        )

    def _assess_discrimination(self, bias_report: Optional[dict]) -> RiskScore:
        if not bias_report:
            return RiskScore(
                name="discrimination",
                score=80.0,
                level=RiskLevel.UNACCEPTABLE,
                rationale="Bias-отчёт не сформирован — невозможно гарантировать справедливость.",
                recommendations=[
                    "Запустить GET /api/bias и проанализировать отчёт",
                    "Обязательно проверять DI/DPD/EOD на каждом обучении",
                ],
            )

        max_violation = 0.0
        violators = []
        for feature, info in bias_report.items():
            di = info.get("disparate_impact")
            if di is None:
                continue
            # отклонение от идеала 1.0; нормируем 0..100
            violation = max(0.0, (1.0 - float(di))) * 100.0
            max_violation = max(max_violation, violation)
            if di < 0.8:
                violators.append(f"{feature} (DI={di:.3f})")

            dpd = abs(float(info.get("demographic_parity_difference", 0.0)))
            eod = abs(float(info.get("equalized_odds_difference", 0.0)))
            max_violation = max(max_violation, min(dpd * 200, 100), min(eod * 200, 100))

        score = min(max_violation, 100.0)
        if score < 20:
            rationale = "Bias-метрики в норме — система не демонстрирует значимой дискриминации."
            recs = ["Регулярно перепроверять при retraining"]
        elif score < 50:
            rationale = "Обнаружены умеренные отклонения от справедливости."
            recs = ["Применить ThresholdOptimizer (POST /api/debias)"]
        else:
            rationale = (
                "Существенная алгоритмическая дискриминация: " + ", ".join(violators)
                if violators
                else "Существенные отклонения по метрикам fairness."
            )
            recs = [
                "Применить митигацию: POST /api/debias",
                "Пересмотреть состав обучающих данных",
                "Не использовать модель в принятии решений без human review",
            ]

        return RiskScore(
            name="discrimination",
            score=score,
            level=_level_from_score(score),
            rationale=rationale,
            recommendations=recs,
        )

    def _assess_opacity(
        self,
        explainer_used: bool,
        sensitive_shap_share: Optional[float],
    ) -> RiskScore:
        if not explainer_used:
            return RiskScore(
                name="opacity",
                score=80.0,
                level=RiskLevel.UNACCEPTABLE,
                rationale="SHAP-объяснения не вычислялись — модель остаётся «чёрным ящиком».",
                recommendations=[
                    "Запустить GET /api/shap для глобальной важности",
                    "Включать SHAP в каждый POST /api/predict",
                ],
            )

        if sensitive_shap_share is None:
            score = 30.0
            rationale = "SHAP применяется, но доля чувствительных атрибутов в важности не оценена."
            recs = ["Оценить sensitive_feature_impact из /api/shap"]
        else:
            share = float(sensitive_shap_share)
            if share < 0.05:
                score = 15.0
                rationale = (
                    f"SHAP подтверждает: чувствительные атрибуты вносят малый вклад "
                    f"({share:.1%} от общей важности)."
                )
                recs = ["Текущий уровень transparency — приемлемый"]
            elif share < 0.15:
                score = 35.0
                rationale = (
                    f"Чувствительные атрибуты дают умеренный вклад ({share:.1%}). "
                    "Часть решений может опираться на них."
                )
                recs = ["Рассмотреть удаление или переработку sensitive features"]
            else:
                score = 60.0
                rationale = (
                    f"Чувствительные атрибуты вносят значительный вклад ({share:.1%}) — "
                    "модель прозрачна, но опирается на демографию."
                )
                recs = [
                    "Удалить sex/race из обучающих признаков",
                    "Применить митигацию (debias)",
                ]

        return RiskScore(
            name="opacity",
            score=score,
            level=_level_from_score(score),
            rationale=rationale,
            recommendations=recs,
        )

    def _assess_accountability(self, audit_log_count: int) -> RiskScore:
        if audit_log_count <= 0:
            return RiskScore(
                name="accountability",
                score=75.0,
                level=RiskLevel.HIGH,
                rationale="Audit log пуст — невозможно отследить, кто и когда получал решения системы.",
                recommendations=[
                    "Убедиться, что таблица audit_log создана",
                    "Делать тестовые predict-запросы для наполнения журнала",
                ],
            )
        if audit_log_count < 100:
            return RiskScore(
                name="accountability",
                score=40.0,
                level=RiskLevel.LIMITED,
                rationale=f"Audit log активен ({audit_log_count} записей) — подотчётность частичная.",
                recommendations=["Поддерживать включенным во всех predict-эндпоинтах"],
            )
        return RiskScore(
            name="accountability",
            score=15.0,
            level=RiskLevel.MINIMAL,
            rationale=f"Audit log активно используется ({audit_log_count} записей).",
            recommendations=["Настроить retention-политику", "Регулярно проводить аудит"],
        )


def _eu_class(level: RiskLevel) -> str:
    return {
        RiskLevel.MINIMAL: "EU AI Act: Minimal Risk — допустимо без ограничений",
        RiskLevel.LIMITED: "EU AI Act: Limited Risk — требуется прозрачность для пользователей",
        RiskLevel.HIGH: "EU AI Act: High Risk — обязательны conformity assessment, документация, human oversight",
        RiskLevel.UNACCEPTABLE: "EU AI Act: Unacceptable Risk — запрещено к эксплуатации в текущем виде",
    }[level]


def _summarize(level: RiskLevel, score: float) -> str:
    return {
        RiskLevel.MINIMAL: f"Система соответствует базовым этическим требованиям (общий риск {score:.1f}/100).",
        RiskLevel.LIMITED: f"Есть ограниченные этические риски (общий риск {score:.1f}/100). Допустимо при соблюдении рекомендаций.",
        RiskLevel.HIGH: f"Высокий совокупный риск ({score:.1f}/100). Эксплуатация требует существенной доработки.",
        RiskLevel.UNACCEPTABLE: f"Неприемлемый уровень риска ({score:.1f}/100). Эксплуатация не рекомендуется.",
    }[level]
