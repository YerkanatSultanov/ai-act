"""
Audit Logger — закрывает риск «отсутствие подотчётности».

Каждый predict-запрос фиксируется в таблице audit_log:
- сами входные данные не сохраняются (только sha256-хэш) — соответствует NFR-05
- сохраняется минимум, необходимый для воспроизводимости решения и аудита
"""

import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd
from sqlalchemy import create_engine, text

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from configs.config import DB_URL, TABLE_AUDIT_LOG

logger = logging.getLogger(__name__)


CREATE_AUDIT_LOG_SQL = f"""
CREATE TABLE IF NOT EXISTS {TABLE_AUDIT_LOG} (
    id BIGSERIAL PRIMARY KEY,
    ts TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    user_id TEXT NOT NULL DEFAULT 'anonymous',
    endpoint TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    prediction INTEGER,
    probability DOUBLE PRECISION,
    sensitive_attrs TEXT,
    model_version TEXT
);
CREATE INDEX IF NOT EXISTS idx_{TABLE_AUDIT_LOG}_ts ON {TABLE_AUDIT_LOG} (ts);
CREATE INDEX IF NOT EXISTS idx_{TABLE_AUDIT_LOG}_endpoint ON {TABLE_AUDIT_LOG} (endpoint);
"""


def _hash_input(payload: Any) -> str:
    """SHA-256 от JSON-представления входа."""
    serialized = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class AuditLogger:
    """
    Журнал предсказаний для соответствия принципу accountability.

    Использование:
        logger = AuditLogger()
        logger.ensure_table()
        logger.log_prediction(
            endpoint="/api/predict",
            input_data={"age": 39, "sex": "Male", ...},
            prediction=1,
            probability=0.78,
            sensitive_attrs={"sex": "Male", "race": "White"},
            model_version="rf_v1.0",
            user_id="anonymous",
        )
        records = logger.query(limit=100)
    """

    def __init__(self, db_url: str = DB_URL):
        self.db_url = db_url

    def ensure_table(self) -> None:
        """Создать таблицу audit_log, если её ещё нет."""
        engine = create_engine(self.db_url)
        try:
            with engine.begin() as conn:
                for stmt in CREATE_AUDIT_LOG_SQL.strip().split(";"):
                    if stmt.strip():
                        conn.execute(text(stmt))
            logger.info(f"Таблица {TABLE_AUDIT_LOG} готова")
        finally:
            engine.dispose()

    def log_prediction(
        self,
        endpoint: str,
        input_data: Any,
        prediction: Optional[int],
        probability: Optional[float] = None,
        sensitive_attrs: Optional[dict] = None,
        model_version: str = "unknown",
        user_id: str = "anonymous",
    ) -> str:
        """
        Записать predict-операцию в audit_log.

        Возвращает hash входа (чтобы вызывающий код мог сослаться на запись).
        """
        input_hash = _hash_input(input_data)
        sensitive_json = (
            json.dumps(sensitive_attrs, ensure_ascii=False) if sensitive_attrs else None
        )

        engine = create_engine(self.db_url)
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        f"""
                        INSERT INTO {TABLE_AUDIT_LOG}
                        (ts, user_id, endpoint, input_hash, prediction, probability, sensitive_attrs, model_version)
                        VALUES (:ts, :user_id, :endpoint, :input_hash, :prediction, :probability, :sensitive_attrs, :model_version)
                        """
                    ),
                    {
                        "ts": datetime.now(timezone.utc),
                        "user_id": user_id,
                        "endpoint": endpoint,
                        "input_hash": input_hash,
                        "prediction": int(prediction) if prediction is not None else None,
                        "probability": float(probability) if probability is not None else None,
                        "sensitive_attrs": sensitive_json,
                        "model_version": model_version,
                    },
                )
        except Exception as e:
            # audit log не должен ломать predict — просто логируем
            logger.warning(f"Не удалось записать audit_log: {e}")
        finally:
            engine.dispose()

        return input_hash

    def query(
        self,
        limit: int = 100,
        offset: int = 0,
        endpoint: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """Выборка записей из audit_log с простыми фильтрами."""
        engine = create_engine(self.db_url)
        try:
            where = []
            params = {"limit": limit, "offset": offset}
            if endpoint:
                where.append("endpoint = :endpoint")
                params["endpoint"] = endpoint
            if user_id:
                where.append("user_id = :user_id")
                params["user_id"] = user_id
            where_sql = ("WHERE " + " AND ".join(where)) if where else ""

            sql = f"""
                SELECT id, ts, user_id, endpoint, input_hash,
                       prediction, probability, sensitive_attrs, model_version
                FROM {TABLE_AUDIT_LOG}
                {where_sql}
                ORDER BY ts DESC
                LIMIT :limit OFFSET :offset
            """
            return pd.read_sql(text(sql), engine, params=params)
        finally:
            engine.dispose()

    def count(self) -> int:
        """Количество записей в audit_log."""
        engine = create_engine(self.db_url)
        try:
            with engine.connect() as conn:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {TABLE_AUDIT_LOG}"))
                return int(result.scalar() or 0)
        except Exception:
            return 0
        finally:
            engine.dispose()
