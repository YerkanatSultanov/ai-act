"""
Privacy module — закрывает риск «нарушение приватности».

Используется библиотека diffprivlib (IBM) — sklearn-совместимая реализация
дифференциальной приватности. Обучение DP-RandomForest добавляет шум
на основе privacy budget ε. Чем меньше ε, тем сильнее приватность,
но тем ниже accuracy.

Дополнительно — простая функция k-anonymity для демонстрации обобщения
квази-идентификаторов на этапе очистки.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

logger = logging.getLogger(__name__)


class DifferentialPrivacyModel:
    """
    Обёртка над diffprivlib.models.RandomForestClassifier.

    Использование:
        dp = DifferentialPrivacyModel(epsilon=1.0)
        dp.fit(X_train, y_train, bounds=(X_train.min().values, X_train.max().values))
        metrics = dp.evaluate(X_test, y_test)
        comparison = dp.compare_with_baseline(baseline_model, X_test, y_test)
    """

    def __init__(self, epsilon: float = 1.0, n_estimators: int = 50, max_depth: int = 5):
        self.epsilon = float(epsilon)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.model = None
        self._is_fit = False

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        bounds: Optional[tuple] = None,
    ) -> "DifferentialPrivacyModel":
        """
        Обучить DP-RandomForest.

        bounds: tuple (lower, upper) — границы признаков. Если None,
            рассчитываются из данных (это раскрывает данные через границы,
            что строго говоря не приватно — для production нужны заранее
            известные границы).
        """
        try:
            from diffprivlib.models import RandomForestClassifier as DPRF
        except ImportError as e:
            raise ImportError(
                "diffprivlib не установлен. Установите: pip install diffprivlib"
            ) from e

        if bounds is None:
            bounds = (X.min().values, X.max().values)

        self.model = DPRF(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            epsilon=self.epsilon,
            bounds=bounds,
            classes=sorted(np.unique(y).tolist()),
        )
        logger.info(f"Обучение DP-RandomForest (ε={self.epsilon})...")
        self.model.fit(X, y)
        self._is_fit = True
        logger.info("DP-модель обучена")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fit:
            raise RuntimeError("DP-модель не обучена. Сначала вызовите fit().")
        return self.model.predict(X)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        if not self._is_fit:
            raise RuntimeError("DP-модель не обучена. Сначала вызовите fit().")
        y_pred = self.predict(X)
        return {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "f1": round(float(f1_score(y, y_pred)), 4),
            "epsilon": self.epsilon,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
        }

    def compare_with_baseline(
        self,
        baseline_model,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict:
        """
        Сравнить DP-модель с baseline по accuracy и F1.

        baseline_model — уже обученная sklearn-модель (RandomForest без DP).
        """
        if not self._is_fit:
            raise RuntimeError("DP-модель не обучена. Сначала вызовите fit().")

        y_pred_dp = self.predict(X_test)
        y_pred_base = baseline_model.predict(X_test)

        baseline_metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred_base)), 4),
            "f1": round(float(f1_score(y_test, y_pred_base)), 4),
            "epsilon": None,  # baseline не приватный
        }
        dp_metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred_dp)), 4),
            "f1": round(float(f1_score(y_test, y_pred_dp)), 4),
            "epsilon": self.epsilon,
        }

        return {
            "baseline": baseline_metrics,
            "dp": dp_metrics,
            "delta": {
                "accuracy_drop": round(
                    baseline_metrics["accuracy"] - dp_metrics["accuracy"], 4
                ),
                "f1_drop": round(baseline_metrics["f1"] - dp_metrics["f1"], 4),
            },
            "interpretation": _interpret_dp_tradeoff(
                self.epsilon,
                baseline_metrics["accuracy"] - dp_metrics["accuracy"],
            ),
        }


def _interpret_dp_tradeoff(epsilon: float, accuracy_drop: float) -> str:
    if epsilon < 0.5:
        privacy_strength = "очень высокая"
    elif epsilon < 1.0:
        privacy_strength = "высокая"
    elif epsilon < 3.0:
        privacy_strength = "средняя"
    elif epsilon < 10.0:
        privacy_strength = "низкая"
    else:
        privacy_strength = "практически отсутствует"

    if accuracy_drop < 0.02:
        cost = "минимальная"
    elif accuracy_drop < 0.05:
        cost = "приемлемая"
    elif accuracy_drop < 0.10:
        cost = "заметная"
    else:
        cost = "значительная"

    return (
        f"При ε={epsilon} приватность {privacy_strength}, "
        f"потеря accuracy {cost} ({accuracy_drop:.2%})."
    )


def apply_k_anonymity(
    df: pd.DataFrame,
    k: int = 5,
    quasi_identifiers: Optional[list] = None,
    age_bin_width: int = 5,
) -> tuple:
    """
    Простая реализация k-anonymity через обобщение возраста и занулирование zip.

    Возвращает (anonymized_df, achieved_k) — фактический k после обобщения.

    Это упрощённая демо-реализация. Для production используйте
    специализированные инструменты (ARX, sdcMicro, mondrian).
    """
    if quasi_identifiers is None:
        quasi_identifiers = ["age"]

    out = df.copy()

    if "age" in quasi_identifiers and "age" in out.columns:
        out["age"] = (out["age"] // age_bin_width) * age_bin_width
        out["age"] = out["age"].astype(str) + "-" + (out["age"].astype(int) + age_bin_width - 1).astype(str)

    # Подсчёт минимального размера эквивалентного класса
    qi_present = [c for c in quasi_identifiers if c in out.columns]
    if not qi_present:
        return out, len(out)

    sizes = out.groupby(qi_present).size()
    achieved_k = int(sizes.min()) if len(sizes) > 0 else 0

    logger.info(
        f"k-anonymity: запрошено k={k}, достигнуто k={achieved_k} "
        f"по квази-идентификаторам {qi_present}"
    )

    return out, achieved_k
