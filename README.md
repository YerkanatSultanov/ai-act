# AI Ethics Dashboard

Прототип системы обнаружения и митигации алгоритмической предвзятости в моделях машинного обучения.

> **Цель проекта:** разработать комплексную модель этической оценки ML-систем — приватность, дискриминация, непрозрачность, подотчётность — с количественной оценкой и маппингом на регуляторную базу EU AI Act.

![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31-FF4B4B)
![MLflow](https://img.shields.io/badge/MLflow-2.10-0194E2)
![fairlearn](https://img.shields.io/badge/fairlearn-0.10-000000)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791)
![License](https://img.shields.io/badge/license-Educational-lightgrey)

---

## Что делает система

На датасете **UCI Adult Census Income** система демонстрирует полный пайплайн ответственного ИИ:

1. **ETL** — загрузка CSV → PostgreSQL (pandas + опционально PySpark).
2. **Очистка и валидация** с автоматическим отчётом качества.
3. **EDA** — описательная статистика, графики Plotly, поиск bias в данных.
4. **ML-модель** — RandomForest с трекингом в MLflow.
5. **Bias detection** — Disparate Impact, Demographic Parity, Equalized Odds через fairlearn.
6. **Bias mitigation** — ThresholdOptimizer.
7. **Explainability** — SHAP с предупреждением о влиянии чувствительных атрибутов.
8. **Privacy** — обучение с дифференциальной приватностью (diffprivlib).
9. **Accountability** — audit log в Postgres с хэшированием входов.
10. **Авторская классификация рисков** — интегральный риск-скор + EU AI Act mapping.
11. **REST API** (FastAPI) и **Streamlit Dashboard** с разделом «Этическая оценка».

---

## Покрытие 4 ключевых этических рисков

| Риск | Реализация в проекте |
|---|---|
| Алгоритмическая дискриминация | [src/ml/bias_detector.py](src/ml/bias_detector.py) — fairlearn |
| Непрозрачность алгоритмов | [src/ml/explainer.py](src/ml/explainer.py) — SHAP |
| Нарушение приватности | [src/ethics/privacy.py](src/ethics/privacy.py) — diffprivlib |
| Отсутствие подотчётности | [src/ethics/audit.py](src/ethics/audit.py) — audit log |

Интегральная оценка: [src/ethics/risk_classifier.py](src/ethics/risk_classifier.py).

---

## Быстрый старт

### Через Docker

```bash
git clone <repo>
cd bigdata-2
cp .env.example .env  # отредактируйте при необходимости
docker compose up
```

После запуска:
- **Dashboard:** http://localhost:8501
- **API + Swagger:** http://localhost:8000/docs
- **MLflow UI:** http://localhost:5000

### Без Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# поднимите Postgres локально, задайте DB_* переменные в .env
python run_all.py                            # ETL + train
streamlit run src/dashboard/app.py           # UI
uvicorn src.api.main:app --port 8000         # API
mlflow ui --port 5000                        # MLflow
```

---

## Документация

| Документ | Содержание |
|---|---|
| [docs/01_SRS.md](docs/01_SRS.md) | Software Requirements Specification |
| [docs/02_UseCase.md](docs/02_UseCase.md) | Use Case диаграмма + сценарии |
| [docs/03_Architecture.md](docs/03_Architecture.md) | C4-схема, компоненты, FAccT mapping |
| [docs/04_DataModel.md](docs/04_DataModel.md) | ER-диаграмма, обоснование PostgreSQL |
| [docs/05_MLOps.md](docs/05_MLOps.md) | MLflow + CI/CD |
| [docs/06_EthicalRisks.md](docs/06_EthicalRisks.md) | Авторская классификация рисков |
| [docs/model_card.md](docs/model_card.md) | Model Card (Mitchell et al., 2019) |
| [docs/datasheet.md](docs/datasheet.md) | Datasheet for Dataset (Gebru et al., 2021) |

---

## Структура проекта

```
bigdata 2/
├── configs/
│   └── config.py                # пути, DB, MLflow, DP-параметры
├── data/
│   ├── raw/adult.csv            # UCI Adult (32k строк)
│   └── processed/model.joblib   # сохранённая модель
├── docs/                        # 8 документов проекта
├── logs/                        # логи и бенчмарки
├── notebooks/
│   ├── eda.ipynb
│   └── spark_comparison.ipynb
├── src/
│   ├── etl/pipeline.py          # ETL pandas
│   ├── cleaning/cleaner.py
│   ├── eda/analysis.py
│   ├── ml/{model,bias_detector,explainer}.py
│   ├── spark/                   # альтернативный ETL + бенчмарк
│   ├── ethics/                  # audit, privacy, risk_classifier
│   ├── mlops/tracking.py        # MLflow обёртки
│   ├── api/main.py              # FastAPI endpoints
│   └── dashboard/app.py         # Streamlit UI
├── tests/
│   ├── unit/                    # 6 файлов
│   └── integration/             # 5 файлов
├── .github/workflows/ci.yml
├── docker-compose.yml
├── Dockerfile
├── Dockerfile.spark
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
└── run_all.py                   # full pipeline runner
```

---

## REST API

Полный список эндпоинтов с примерами — на Swagger: http://localhost:8000/docs

Ключевые:

| Метод | Путь | Назначение |
|---|---|---|
| POST | `/api/upload` | Загрузить CSV |
| POST | `/api/process` | Очистка + валидация |
| POST | `/api/train` | Обучить модель |
| GET | `/api/metrics` | Метрики модели |
| GET | `/api/bias` | Bias-отчёт по sex и race |
| POST | `/api/debias?feature=sex` | Митигация ThresholdOptimizer |
| GET | `/api/shap` | Глобальная SHAP важность |
| POST | `/api/predict` | Single prediction (с audit log) |
| GET | `/api/audit` | Журнал предсказаний |
| POST | `/api/privacy/train-dp?epsilon=1.0` | Обучить DP-модель |
| GET | `/api/privacy/compare` | Baseline vs DP |
| GET | `/api/risk-score` | **Интегральный риск-скор + EU AI Act** |
| POST | `/api/pipeline` | Полный пайплайн одной командой |

---

## Запуск тестов

```bash
pytest                 # с coverage и fail-under=50
pytest -m unit         # только юниты
pytest -m integration  # только интеграционные
```

---

## Spark benchmark

```bash
docker compose run spark-bench
# либо локально (нужен Java 17):
python -m src.spark.benchmark
```

Результаты — в `logs/benchmarks/benchmark_<ts>.json` и в `notebooks/spark_comparison.ipynb`.

---

## Лицензия

Проект имеет образовательный и исследовательский характер. Не предназначен для production-использования в системах принятия решений (найм, кредитный скоринг и т.п.).

Датасет UCI Adult — public domain, источник: https://archive.ics.uci.edu/ml/datasets/adult.
