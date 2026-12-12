# Архитектура системы

**Документ к проекту:** AI Ethics Dashboard
**Стандарт описания:** упрощённый C4 (контекст + контейнеры + компоненты)

---

## 1. Контекстная диаграмма

```mermaid
graph LR
    User[Пользователь<br/>браузер]
    Auditor[Аудитор<br/>этичности]
    MLEng[ML-инженер]

    System[("AI Ethics<br/>Dashboard")]

    UCI[UCI Adult Dataset<br/>CSV]
    MLflowUI[MLflow UI<br/>http://:5000]

    User -->|HTTP| System
    Auditor -->|HTTP| System
    MLEng -->|HTTP / CLI| System
    UCI -.исходные данные.-> System
    System -->|tracking| MLflowUI
```

---

## 2. Диаграмма контейнеров

```mermaid
graph TB
    Browser[Web Browser]

    subgraph Docker["Docker Compose"]
        Streamlit[Streamlit Dashboard<br/>:8501<br/>Python 3.11]
        FastAPI[FastAPI REST API<br/>:8000<br/>Python 3.11]
        Postgres[(PostgreSQL 16<br/>:5432)]
        MLflow[MLflow Server<br/>:5000<br/>file store]
        SparkBench[Spark Benchmark<br/>опционально<br/>OpenJDK 17]
    end

    FS[(File System<br/>data/, mlruns/, logs/)]

    Browser --> Streamlit
    Browser --> FastAPI
    Streamlit --> FastAPI
    Streamlit --> Postgres
    FastAPI --> Postgres
    FastAPI --> MLflow
    FastAPI --> FS
    SparkBench --> Postgres
    SparkBench --> FS
    MLflow --> FS
```

---

## 3. Компоненты внутри FastAPI

```mermaid
graph LR
    API[API Layer<br/>src/api/main.py]

    subgraph Domain["Доменные модули"]
        ETL[ETL<br/>src/etl/pipeline.py]
        Cleaner[Cleaning<br/>src/cleaning/cleaner.py]
        EDA[EDA<br/>src/eda/analysis.py]
        ML[ML Model<br/>src/ml/model.py]
        Bias[Bias Detector<br/>src/ml/bias_detector.py]
        Explain[Explainer<br/>src/ml/explainer.py]
    end

    subgraph Ethics["Этический блок"]
        Audit[Audit Logger<br/>src/ethics/audit.py]
        Privacy[DP Wrapper<br/>src/ethics/privacy.py]
        Risk[Risk Classifier<br/>src/ethics/risk_classifier.py]
    end

    subgraph MLOps["MLOps"]
        Tracking[MLflow Tracking<br/>src/mlops/tracking.py]
    end

    API --> ETL
    API --> Cleaner
    API --> ML
    API --> Bias
    API --> Explain
    API --> Audit
    API --> Privacy
    API --> Risk
    ML --> Tracking
    Bias --> Tracking
    Risk --> Bias
    Risk --> Explain
    Risk --> Audit
    Risk --> Privacy
```

---

## 4. Поток данных

1. **Источник:** `data/raw/adult.csv` (32k строк UCI Adult).
2. **ETL:** pandas (или Spark в режиме бенчмарка) → `raw_data` в Postgres.
3. **Cleaning:** `raw_data` → `clean_data` (валидация диапазонов, категорий, дедупликация).
4. **ML training:** `clean_data` → train/test split → RandomForest. Параметры/метрики/артефакты → MLflow.
5. **Inference:** запрос → predict → SHAP → запись в `audit_log` → JSON ответ.
6. **Ethical assessment:** агрегация bias_report + SHAP + audit + privacy → Risk Score → EU AI Act класс.

---

## 5. Mapping компонентов на принципы FAccT

| Компонент | Fairness | Accountability | Transparency | Privacy |
|---|:---:|:---:|:---:|:---:|
| ETL Pipeline | — | — | — | — |
| Data Cleaner | — | — | ✓ (отчёт качества) | — |
| EDA Analyzer | ✓ (bias в данных) | — | ✓ | — |
| ML Model | — | — | — | — |
| Bias Detector | **✓** | — | ✓ | — |
| Explainer (SHAP) | — | — | **✓** | — |
| Audit Logger | — | **✓** | ✓ | ✓ (хэш) |
| DP Privacy | — | — | — | **✓** |
| Risk Classifier | ✓ | ✓ | ✓ | ✓ |
| MLflow Tracking | — | ✓ | ✓ | — |

Жирным отмечены компоненты, которые являются **первичными носителями** принципа.

---

## 6. Обоснование стека

| Технология | Альтернативы | Почему выбрано |
|---|---|---|
| **Python 3.11** | Java, Go, R | Стандарт для ML, поддержка scikit-learn / fairlearn / SHAP / MLflow |
| **FastAPI** | Flask, Django REST | Async, type-hints, автоматический Swagger, низкий overhead |
| **Streamlit** | Dash, Gradio, custom React | Минимальный код для аналитического UI, быстрая итерация |
| **PostgreSQL 16** | SQLite, MongoDB | ACID, типизация, JSON-поля, prod-ready, поддержка миграций |
| **scikit-learn / RandomForest** | XGBoost, LightGBM | Простота, интерпретируемость, поддержка fairlearn и SHAP TreeExplainer |
| **fairlearn** | aif360, themis-ml | Maintained Microsoft, sklearn-compat, есть post-processing mitigators |
| **SHAP** | LIME, ELI5 | Game-theoretic, точные значения для tree models |
| **MLflow** | Weights&Biases, DVC | Self-hosted, file backend без зависимостей, model registry |
| **PySpark** | Dask, Polars | Стандарт enterprise Big Data, JDBC к Postgres |
| **diffprivlib** (IBM) | opacus (PyTorch only), tensorflow-privacy | Sklearn-совместим, поддерживает табличные модели |
| **Docker Compose** | Kubernetes | Достаточно для прототипа, минимум конфига |
| **GitHub Actions** | GitLab CI, Jenkins | Бесплатно для public репозиториев, простая интеграция |

---

## 7. Соответствие архитектуры этическим принципам

Архитектура спроектирована так, чтобы каждый из 4 этических рисков имел **выделенный архитектурный компонент**:

| Риск | Архитектурный компонент | Точка контроля |
|---|---|---|
| Дискриминация | `src/ml/bias_detector.py` | Метрики DI/DPD/EOD на каждом обучении логируются в MLflow |
| Непрозрачность | `src/ml/explainer.py` | SHAP вычисляется при `/api/predict` и для отчёта |
| Приватность | `src/ethics/privacy.py` | Опц. DP-режим обучения; audit log хранит только хэш |
| Подотчётность | `src/ethics/audit.py` + таблица `audit_log` | Каждый predict оставляет след |

Этот mapping — прямой перевод теоретической классификации в исполняемую архитектуру.
