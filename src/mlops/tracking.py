"""
MLflow tracking — версионирование моделей и данных.

Версионирование данных реализовано через SHA-256 от первых 1 МБ CSV-файла
и сохраняется как параметр run-а (см. NIRM, требование «Версионирование
данных и моделей»).
"""

import hashlib
import logging
import os
import sys
from contextlib import contextmanager
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from configs.config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI

logger = logging.getLogger(__name__)


def setup_mlflow(experiment: str = MLFLOW_EXPERIMENT) -> None:
    """Инициализация MLflow tracking URI и эксперимента."""
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow не установлен — tracking отключён")
        return

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment)
    logger.info(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    logger.info(f"MLflow experiment: {experiment}")


def compute_dataset_hash(csv_path: str, chunk_size: int = 1024 * 1024) -> str:
    """SHA-256 от первого мегабайта CSV — стабильный идентификатор версии данных."""
    if not os.path.exists(csv_path):
        return "missing"
    h = hashlib.sha256()
    with open(csv_path, "rb") as f:
        chunk = f.read(chunk_size)
        h.update(chunk)
    return h.hexdigest()[:16]


@contextmanager
def log_run(run_name: Optional[str] = None, tags: Optional[dict] = None):
    """
    Контекстный менеджер вокруг mlflow.start_run.

    Использование:
        with log_run(run_name="train_v1", tags={"dataset": "uci_adult"}) as run:
            mlflow.log_params({...})
            mlflow.log_metrics({...})
    Если mlflow не установлен — yield None и тихо ничего не делает.
    """
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow не установлен — пропускаем логирование")
        yield None
        return

    setup_mlflow()
    with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
        try:
            yield run
        except Exception:
            mlflow.set_tag("status", "failed")
            raise


def log_bias_metrics(bias_report: dict, prefix: str = "bias") -> None:
    """Логирует метрики bias в текущий MLflow run."""
    try:
        import mlflow
    except ImportError:
        return

    for feature, info in bias_report.items():
        for metric_key in (
            "disparate_impact",
            "demographic_parity_difference",
            "demographic_parity_ratio",
            "equalized_odds_difference",
        ):
            value = info.get(metric_key)
            if value is None:
                continue
            try:
                mlflow.log_metric(f"{prefix}_{feature}_{metric_key}", float(value))
            except Exception as e:
                logger.warning(f"log_metric failed for {feature}/{metric_key}: {e}")


def log_privacy_metrics(comparison: dict) -> None:
    """Логирует результат сравнения baseline vs DP."""
    try:
        import mlflow
    except ImportError:
        return

    for category in ("baseline", "dp"):
        block = comparison.get(category, {})
        for metric, value in block.items():
            if value is None:
                continue
            try:
                mlflow.log_metric(f"{category}_{metric}", float(value))
            except (TypeError, ValueError):
                pass

    delta = comparison.get("delta", {})
    for metric, value in delta.items():
        try:
            mlflow.log_metric(f"delta_{metric}", float(value))
        except (TypeError, ValueError):
            pass
