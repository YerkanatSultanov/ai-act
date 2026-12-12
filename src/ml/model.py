import sys
import os
import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)
from sqlalchemy import create_engine
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from configs.config import DB_URL, TABLE_CLEAN, SENSITIVE_FEATURES, TARGET, TEST_SIZE, RANDOM_STATE, RAW_CSV
from src.mlops.tracking import compute_dataset_hash, log_run, setup_mlflow

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


class BiasAwareModel:

    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.feature_columns = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.sensitive_train = None
        self.sensitive_test = None
        self.mlflow_run_id = None
        self.dataset_hash = None
        self.model_version = None

    def load_data(self) -> pd.DataFrame:
        engine = create_engine(DB_URL)
        df = pd.read_sql_table(TABLE_CLEAN, engine)
        engine.dispose()
        logger.info(f"Загружено из БД: {len(df)} записей")
        return df

    def prepare_features(self, df: pd.DataFrame) -> tuple:
        df_ml = df.copy()

        sensitive = df_ml[SENSITIVE_FEATURES].copy()

        categorical_cols = df_ml.select_dtypes(include='object').columns
        for col in categorical_cols:
            if col == TARGET:
                continue
            le = LabelEncoder()
            df_ml[col] = le.fit_transform(df_ml[col].astype(str))
            self.label_encoders[col] = le

        drop_cols = [TARGET, 'income_binary']
        X = df_ml.drop(columns=[c for c in drop_cols if c in df_ml.columns])
        y = df_ml['income_binary'] if 'income_binary' in df_ml.columns else (df_ml[TARGET] == '>50K').astype(int)

        self.feature_columns = X.columns.tolist()

        return X, y, sensitive

    def split_data(self, X, y, sensitive):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        self.sensitive_train = sensitive.loc[self.X_train.index]
        self.sensitive_test = sensitive.loc[self.X_test.index]

        logger.info(f"Train: {len(self.X_train)}, Test: {len(self.X_test)}")
        logger.info(f"Positive rate train: {self.y_train.mean():.4f}")
        logger.info(f"Positive rate test: {self.y_test.mean():.4f}")

    def train(self):
        logger.info("Обучение Random Forest...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        self.model.fit(self.X_train, self.y_train)
        logger.info("Модель обучена")

    def evaluate(self) -> dict:
        y_pred = self.model.predict(self.X_test)
        y_proba = self.model.predict_proba(self.X_test)[:, 1]

        metrics = {
            "accuracy": round(accuracy_score(self.y_test, y_pred), 4),
            "precision": round(precision_score(self.y_test, y_pred), 4),
            "recall": round(recall_score(self.y_test, y_pred), 4),
            "f1": round(f1_score(self.y_test, y_pred), 4),
            "auc_roc": round(roc_auc_score(self.y_test, y_proba), 4),
        }

        logger.info("=== МЕТРИКИ МОДЕЛИ ===")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v}")

        return metrics

    def get_predictions(self) -> np.ndarray:
        return self.model.predict(self.X_test)

    def get_probabilities(self) -> np.ndarray:
        return self.model.predict_proba(self.X_test)[:, 1]

    def save_model(self, path: str = None):
        if path is None:
            path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed', 'model.joblib')
        joblib.dump(self.model, path)
        logger.info(f"Модель сохранена: {path}")

    def run_full_pipeline(self) -> dict:
        """
        Полный пайплайн обучения с MLflow-трекингом.
        Параметры, метрики и артефакты логируются в эксперимент ai_ethics_dashboard.
        """
        setup_mlflow()
        self.dataset_hash = compute_dataset_hash(RAW_CSV)

        with log_run(
            run_name=f"rf_train",
            tags={
                "dataset": "uci_adult",
                "dataset_hash": self.dataset_hash,
                "sensitive_features": ",".join(SENSITIVE_FEATURES),
                "model_type": "RandomForestClassifier",
            },
        ) as run:
            df = self.load_data()
            X, y, sensitive = self.prepare_features(df)
            self.split_data(X, y, sensitive)
            self.train()
            metrics = self.evaluate()
            self.save_model()

            # MLflow логирование (если установлен)
            if run is not None:
                try:
                    import mlflow
                    import mlflow.sklearn

                    mlflow.log_params({
                        "n_estimators": 100,
                        "max_depth": 15,
                        "test_size": TEST_SIZE,
                        "random_state": RANDOM_STATE,
                        "dataset_hash": self.dataset_hash,
                        "feature_count": len(self.feature_columns),
                        "train_size": len(self.X_train),
                        "test_size_rows": len(self.X_test),
                    })
                    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

                    model_path = os.path.join(
                        os.path.dirname(__file__), '..', '..', 'data', 'processed', 'model.joblib'
                    )
                    if os.path.exists(model_path):
                        mlflow.log_artifact(model_path, artifact_path="model_artifacts")
                    mlflow.sklearn.log_model(self.model, artifact_path="sklearn_model")

                    self.mlflow_run_id = run.info.run_id
                    self.model_version = self.mlflow_run_id[:8]
                    logger.info(f"MLflow run_id: {self.mlflow_run_id}")
                except Exception as e:
                    logger.warning(f"MLflow логирование не выполнено: {e}")

        return metrics


if __name__ == "__main__":
    model = BiasAwareModel()
    metrics = model.run_full_pipeline()
    print("\n=== РЕЗУЛЬТАТЫ ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
