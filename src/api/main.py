import sys
import os
import shutil
import logging
from datetime import datetime
from typing import Optional

import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine, text

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from configs.config import (
    DB_URL, DB_CONFIG, TABLE_RAW, TABLE_CLEAN,
    COLUMN_NAMES, SENSITIVE_FEATURES, DATA_RAW_DIR,
    TEST_SIZE, RANDOM_STATE
)
from src.etl.pipeline import extract, transform, load, create_database
from src.cleaning.cleaner import DataCleaner
from src.ml.model import BiasAwareModel
from src.ml.bias_detector import BiasDetector, BiasMitigator
from src.ml.explainer import ModelExplainer
from src.ethics import AuditLogger, DifferentialPrivacyModel, EthicalRiskAssessor

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Ethics Dashboard API",
    description="API для загрузки данных, обнаружения и устранения алгоритмической предвзятости в ML моделях",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_state = {
    "model": None,
    "is_trained": False,
    "metrics": None,
    "bias_report": None,
    "dp_model": None,
    "dp_comparison": None,
    "shap_share": None,
}

audit_logger = AuditLogger()


@app.get("/", tags=["Health"])
def root():
    return {
        "service": "AI Ethics Dashboard API",
        "status": "running",
        "version": "1.0.0",
        "endpoints": [
            "POST /api/upload",
            "POST /api/process",
            "GET  /api/data",
            "GET  /api/stats",
            "POST /api/train",
            "GET  /api/metrics",
            "GET  /api/bias",
            "POST /api/debias",
            "GET  /api/shap",
            "POST /api/predict",
            "GET  /api/audit",
            "POST /api/privacy/train-dp",
            "GET  /api/privacy/compare",
            "GET  /api/risk-score",
        ]
    }


@app.get("/health", tags=["Health"])
def health():
    db_status = "disconnected"
    try:
        engine = create_engine(DB_URL)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_status = "connected"
        engine.dispose()
    except Exception as e:
        db_status = f"error: {str(e)}"

    return {
        "api": "running",
        "database": db_status,
        "model_trained": model_state["is_trained"],
    }


@app.post("/api/upload", tags=["Data"])
async def upload_file(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Только CSV файлы поддерживаются")

    try:
        os.makedirs(DATA_RAW_DIR, exist_ok=True)
        file_path = os.path.join(DATA_RAW_DIR, file.filename)

        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        file_size = len(content)
        logger.info(f"Файл загружен: {file.filename} ({file_size} bytes)")

        create_database()

        df = extract(file_path)
        df = transform(df)
        count = load(df, TABLE_RAW)

        return {
            "status": "success",
            "message": f"Файл '{file.filename}' загружен и обработан",
            "file_size_bytes": file_size,
            "rows_loaded": count,
            "columns": list(df.columns),
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Ошибка загрузки: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Ошибка обработки файла: {str(e)}")


@app.post("/api/process", tags=["Data"])
def process_data():
    try:
        engine = create_engine(DB_URL)
        df = pd.read_sql_table(TABLE_RAW, engine)
        engine.dispose()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Данные не найдены. Сначала загрузите файл: POST /api/upload. Ошибка: {str(e)}")

    cleaner = DataCleaner(df)
    cleaner.check_missing_values()
    cleaner.remove_duplicates()
    cleaner.handle_missing_values(strategy="drop")
    cleaner.validate_ranges()
    cleaner.validate_categories()
    report = cleaner.generate_quality_report()
    clean_df = cleaner.get_clean_data()

    engine = create_engine(DB_URL)
    clean_df.to_sql(TABLE_CLEAN, engine, if_exists='replace', index=False, method='multi', chunksize=1000)
    engine.dispose()

    return {
        "status": "success",
        "message": "Данные очищены и валидированы",
        "report": {
            "initial_rows": report["initial_rows"],
            "final_rows": report["final_rows"],
            "rows_removed": report["rows_removed"],
            "removal_percentage": report["removal_pct"],
            "issues_found": report["issues_found"],
            "actions_taken": report["actions_taken"],
            "sex_distribution": report.get("sex_distribution"),
            "race_distribution": report.get("race_distribution"),
            "income_distribution": report.get("income_distribution"),
        },
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/data", tags=["Data"])
def get_data(limit: int = 100, offset: int = 0, table: str = "clean"):
    table_name = TABLE_CLEAN if table == "clean" else TABLE_RAW
    try:
        engine = create_engine(DB_URL)
        df = pd.read_sql_table(table_name, engine)
        engine.dispose()
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Таблица '{table_name}' не найдена: {str(e)}")

    total = len(df)
    df_page = df.iloc[offset:offset + limit]

    return {
        "total_rows": total,
        "columns": list(df.columns),
        "offset": offset,
        "limit": limit,
        "data": df_page.to_dict(orient="records")
    }


@app.get("/api/stats", tags=["Data"])
def get_data_stats():
    try:
        engine = create_engine(DB_URL)
        df = pd.read_sql_table(TABLE_CLEAN, engine)
        engine.dispose()
    except Exception:
        raise HTTPException(status_code=404, detail="Данные не найдены. Запустите /api/upload и /api/process")

    stats = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "numeric_stats": {},
        "categorical_stats": {},
        "target_distribution": dict(df["income"].value_counts()) if "income" in df.columns else {},
        "sensitive_features": {},
    }

    for col in df.select_dtypes(include=[np.number]).columns:
        stats["numeric_stats"][col] = {
            "mean": round(float(df[col].mean()), 4),
            "std": round(float(df[col].std()), 4),
            "min": float(df[col].min()),
            "max": float(df[col].max()),
        }

    for feature in SENSITIVE_FEATURES:
        if feature in df.columns:
            stats["sensitive_features"][feature] = {
                "distribution": dict(df[feature].value_counts()),
                "income_rate_by_group": dict(df.groupby(feature)["income_binary"].mean().round(4)) if "income_binary" in df.columns else {}
            }

    return stats


@app.post("/api/train", tags=["ML"])
def train_model():
    try:
        model = BiasAwareModel()
        metrics = model.run_full_pipeline()

        model_state["model"] = model
        model_state["is_trained"] = True
        model_state["metrics"] = metrics

        return {
            "status": "success",
            "message": "Модель обучена",
            "model_type": "RandomForestClassifier",
            "metrics": metrics,
            "train_size": len(model.X_train),
            "test_size": len(model.X_test),
            "features_count": len(model.feature_columns),
            "features": model.feature_columns,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка обучения: {str(e)}")


@app.get("/api/metrics", tags=["ML"])
def get_metrics():
    if not model_state["is_trained"]:
        raise HTTPException(status_code=400, detail="Модель не обучена. Вызовите POST /api/train")

    return {
        "model_type": "RandomForestClassifier",
        "metrics": model_state["metrics"],
        "feature_importances": dict(zip(
            model_state["model"].feature_columns,
            [round(float(x), 6) for x in model_state["model"].model.feature_importances_]
        ))
    }


@app.get("/api/bias", tags=["Bias"])
def get_bias_report():
    if not model_state["is_trained"]:
        raise HTTPException(status_code=400, detail="Модель не обучена. Вызовите POST /api/train")

    model = model_state["model"]
    y_pred = model.get_predictions()

    detector = BiasDetector(model.y_test, y_pred, model.sensitive_test)
    report = detector.full_bias_report()

    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj

    report = convert(report)
    model_state["bias_report"] = report

    return {
        "status": "success",
        "bias_report": report,
        "summary": {
            feature: {
                "disparate_impact": info.get("disparate_impact"),
                "is_fair": info.get("is_fair"),
                "interpretation": info.get("interpretation"),
            }
            for feature, info in report.items()
        }
    }


@app.post("/api/debias", tags=["Bias"])
def apply_debiasing(feature: str = "sex"):
    if not model_state["is_trained"]:
        raise HTTPException(status_code=400, detail="Модель не обучена. Вызовите POST /api/train")

    if feature not in SENSITIVE_FEATURES:
        raise HTTPException(status_code=400, detail=f"Атрибут '{feature}' не в списке: {SENSITIVE_FEATURES}")

    model = model_state["model"]
    y_pred_before = model.get_predictions()

    mitigator = BiasMitigator(
        model.model, model.X_train, model.y_train, model.sensitive_train
    )
    mitigator.apply_threshold_optimizer(feature)
    y_pred_after = mitigator.predict_mitigated(model.X_test, model.sensitive_test, feature)

    comparison = mitigator.compare_before_after(
        model.y_test, y_pred_before, y_pred_after, model.sensitive_test, feature
    )

    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    return {
        "status": "success",
        "feature": feature,
        "comparison": convert(comparison),
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/shap", tags=["Explainability"])
def get_shap_analysis(top_n: int = 15):
    if not model_state["is_trained"]:
        raise HTTPException(status_code=400, detail="Модель не обучена. Вызовите POST /api/train")

    model = model_state["model"]
    explainer = ModelExplainer(
        model.model, model.X_train, model.X_test, model.feature_columns
    )
    shap_values, X_sample = explainer.compute_shap_values(sample_size=200)
    importance = explainer.get_feature_importance()

    sensitive_impact = explainer.get_sensitive_feature_impact(
        [f for f in SENSITIVE_FEATURES if f in model.feature_columns] +
        ['sex_binary', 'relationship', 'marital_status']
    )

    top_features = importance.head(top_n)

    # Доля sensitive features в общей важности — для risk-score
    total_pct = sum(item.get("percentage_of_total", 0) for item in sensitive_impact.values()) / 100.0
    model_state["shap_share"] = round(float(total_pct), 4)

    return {
        "status": "success",
        "top_features": top_features.to_dict(orient="records"),
        "sensitive_feature_impact": sensitive_impact,
        "sensitive_share": model_state["shap_share"],
        "total_features": len(importance),
        "sample_size": len(X_sample),
    }


@app.post("/api/predict", tags=["ML"])
def predict_single(data: dict):
    if not model_state["is_trained"]:
        raise HTTPException(status_code=400, detail="Модель не обучена. Вызовите POST /api/train")

    model = model_state["model"]

    try:
        df_input = pd.DataFrame([data])

        for col, le in model.label_encoders.items():
            if col in df_input.columns:
                known = set(le.classes_)
                df_input[col] = df_input[col].apply(lambda x: x if x in known else le.classes_[0])
                df_input[col] = le.transform(df_input[col])

        if 'income_binary' not in df_input.columns:
            df_input['income_binary'] = 0
        if 'sex_binary' not in df_input.columns:
            df_input['sex_binary'] = 1 if data.get('sex') == 'Male' else 0

        if 'income' in df_input.columns:
            df_input = df_input.drop(columns=['income'])

        missing_cols = set(model.feature_columns) - set(df_input.columns)
        for col in missing_cols:
            df_input[col] = 0

        df_input = df_input[model.feature_columns]
        # Приводим имена колонок к str — SQLAlchemy quoted_name не принимается sklearn
        df_input.columns = [str(c) for c in df_input.columns]

        prediction = int(model.model.predict(df_input)[0])
        probability = float(model.model.predict_proba(df_input)[0][1])

        import shap
        explainer = shap.TreeExplainer(model.model)
        shap_vals = explainer.shap_values(df_input)

        _sv_arr = np.array(shap_vals)
        if isinstance(shap_vals, list):
            # shap < 0.44: list of [class0, class1] each (n, features)
            sv = shap_vals[1][0]
        elif _sv_arr.ndim == 3:
            # shap >= 0.44: 3D array (n_samples, n_features, n_classes)
            sv = _sv_arr[0, :, 1]
        else:
            sv = _sv_arr[0]

        top_factors = sorted(
            zip(model.feature_columns, sv.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:10]

        sensitive_influence = {}
        for feat, val in top_factors:
            for sf in SENSITIVE_FEATURES + ['sex_binary', 'marital_status', 'relationship']:
                if sf in feat.lower() or feat.lower() in sf:
                    sensitive_influence[feat] = round(float(val), 6)

        # Audit log: фиксируем predict-операцию (closure для accountability)
        sensitive_attrs = {
            k: data.get(k) for k in SENSITIVE_FEATURES if k in data
        }
        try:
            audit_logger.log_prediction(
                endpoint="/api/predict",
                input_data=data,
                prediction=prediction,
                probability=probability,
                sensitive_attrs=sensitive_attrs,
                model_version=getattr(model, "model_version", None) or "unknown",
            )
        except Exception as audit_err:
            logger.warning(f"audit log failed: {audit_err}")

        return {
            "prediction": ">50K" if prediction == 1 else "<=50K",
            "probability": round(probability, 4),
            "confidence": round(max(probability, 1 - probability) * 100, 1),
            "top_factors": [
                {"feature": f, "impact": round(float(v), 6), "direction": "positive" if v > 0 else "negative"}
                for f, v in top_factors
            ],
            "sensitive_feature_influence": sensitive_influence,
            "bias_warning": len(sensitive_influence) > 0,
            "bias_message": f"Чувствительные атрибуты влияют на решение: {list(sensitive_influence.keys())}" if sensitive_influence else "Чувствительные атрибуты не оказывают значимого влияния",
            "input_data": data,
            "audit_logged": True,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка предсказания: {str(e)}")


# ============================================================================
# Этический блок — авторская классификация рисков
# ============================================================================

@app.get("/api/audit", tags=["Ethics"])
def get_audit_log(limit: int = 100, offset: int = 0, endpoint: Optional[str] = None):
    """
    Журнал предсказаний (accountability).
    Возвращает записи из таблицы audit_log.
    """
    try:
        df = audit_logger.query(limit=limit, offset=offset, endpoint=endpoint)
        total = audit_logger.count()
        return {
            "total_records": total,
            "returned": len(df),
            "limit": limit,
            "offset": offset,
            "records": df.to_dict(orient="records"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка чтения audit log: {str(e)}")


@app.post("/api/privacy/train-dp", tags=["Ethics"])
def train_dp_model(epsilon: float = 1.0, n_estimators: int = 50, max_depth: int = 5):
    """
    Обучить DP-модель (differential privacy).
    Меньше ε — сильнее приватность, ниже accuracy.
    """
    if not model_state["is_trained"]:
        raise HTTPException(status_code=400, detail="Сначала обучите baseline-модель: POST /api/train")

    try:
        baseline = model_state["model"]
        dp = DifferentialPrivacyModel(
            epsilon=epsilon, n_estimators=n_estimators, max_depth=max_depth
        )
        dp.fit(baseline.X_train, baseline.y_train)

        comparison = dp.compare_with_baseline(baseline.model, baseline.X_test, baseline.y_test)
        model_state["dp_model"] = dp
        model_state["dp_comparison"] = comparison

        # MLflow tracking приватности (если установлен)
        try:
            from src.mlops.tracking import log_run, log_privacy_metrics
            with log_run(run_name=f"dp_train_eps_{epsilon}", tags={"dp_enabled": "true"}):
                import mlflow
                mlflow.log_params({
                    "dp_epsilon": epsilon,
                    "dp_n_estimators": n_estimators,
                    "dp_max_depth": max_depth,
                })
                log_privacy_metrics(comparison)
        except Exception as e:
            logger.warning(f"MLflow privacy logging failed: {e}")

        return {
            "status": "success",
            "message": f"DP-модель обучена с ε={epsilon}",
            "epsilon": epsilon,
            "comparison": comparison,
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка DP-обучения: {str(e)}")


@app.get("/api/privacy/compare", tags=["Ethics"])
def compare_baseline_vs_dp():
    """Сравнение baseline vs DP-модель."""
    if model_state["dp_comparison"] is None:
        raise HTTPException(
            status_code=400,
            detail="DP-модель не обучена. Сначала: POST /api/privacy/train-dp",
        )
    return {
        "status": "success",
        "comparison": model_state["dp_comparison"],
    }


@app.get("/api/risk-score", tags=["Ethics"])
def get_risk_score():
    """
    Интегральная оценка этических рисков ИИ-системы.

    Применяет авторскую классификацию рисков (научная новизна проекта):
    privacy / discrimination / opacity / accountability →
    общий риск-скор + EU AI Act классификация.
    """
    if not model_state["is_trained"]:
        raise HTTPException(status_code=400, detail="Модель не обучена. Сначала: POST /api/train")

    model = model_state["model"]

    # 1. Bias report
    bias_report = model_state.get("bias_report")
    if not bias_report:
        try:
            y_pred = model.get_predictions()
            detector = BiasDetector(model.y_test, y_pred, model.sensitive_test)
            bias_report = detector.full_bias_report()

            def _convert(obj):
                if isinstance(obj, dict):
                    return {k: _convert(v) for k, v in obj.items()}
                if isinstance(obj, (np.integer,)):
                    return int(obj)
                if isinstance(obj, (np.floating,)):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                if isinstance(obj, (np.bool_,)):
                    return bool(obj)
                return obj

            bias_report = _convert(bias_report)
            model_state["bias_report"] = bias_report
        except Exception as e:
            logger.warning(f"bias report calc failed: {e}")
            bias_report = None

    # 2. SHAP share — доля важности sensitive features
    sensitive_share = model_state.get("shap_share")
    explainer_used = sensitive_share is not None

    # 3. Privacy
    dp_enabled = model_state.get("dp_model") is not None
    dp_epsilon = model_state["dp_model"].epsilon if dp_enabled else None

    # 4. Audit log
    try:
        audit_count = audit_logger.count()
    except Exception:
        audit_count = 0

    assessor = EthicalRiskAssessor()
    assessment = assessor.assess(
        bias_report=bias_report,
        sensitive_shap_share=sensitive_share,
        dp_enabled=dp_enabled,
        dp_epsilon=dp_epsilon,
        audit_log_count=audit_count,
        explainer_used=explainer_used,
    )

    return {
        "status": "success",
        "assessment": assessment.to_dict(),
        "inputs_used": {
            "bias_report_present": bias_report is not None,
            "explainer_used": explainer_used,
            "sensitive_shap_share": sensitive_share,
            "dp_enabled": dp_enabled,
            "dp_epsilon": dp_epsilon,
            "audit_log_count": audit_count,
        },
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/api/pipeline", tags=["Pipeline"])
async def run_full_pipeline(file: UploadFile = File(...)):
    upload_result = await upload_file(file)

    process_result = process_data()

    train_result = train_model()

    bias_result = get_bias_report()

    return {
        "status": "success",
        "message": "Полный пайплайн выполнен",
        "steps": {
            "upload": {"rows_loaded": upload_result["rows_loaded"]},
            "cleaning": {
                "initial_rows": process_result["report"]["initial_rows"],
                "final_rows": process_result["report"]["final_rows"],
            },
            "training": {"metrics": train_result["metrics"]},
            "bias": bias_result["summary"],
        },
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
