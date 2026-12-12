---
title: "Отчёт по СРМ — Рубежный контроль 2"
subtitle: "AI Ethics Dashboard"
author: "Сұлтанов Ерқанат Боранбайұлы"
date: "2026"
geometry: margin=2cm
fontsize: 11pt
mainfont: "Arial"
---

# Отчёт по самостоятельной работе магистранта

## Дисциплина: BD 1203 «BIG-DATA (Аналитика больших массивов данных)»

**Тема проекта:** AI Ethics Dashboard — система обнаружения и митигации алгоритмической предвзятости в моделях машинного обучения

**Магистрант:** Сұлтанов Ерқанат Боранбайұлы
**ОП:** 7M06101 «Программная инженерия»
**Семестр:** 1 курс, 2 семестр
**Год:** 2026
**Период РК2:** 8–15 неделя

---

## Введение

Настоящий отчёт документирует выполнение второй половины плана СРМ (недели 8–15). Первая половина (недели 1–7) — постановка задачи, проектирование архитектуры, ETL-пайплайн, очистка данных и EDA — сдана в РК1.

В рамках РК2 реализованы:

1. Масштабируемая обработка данных через Apache Spark (неделя 8)
2. ML-модуль с переобучением (неделя 9)
3. MLOps-инфраструктура: MLflow + CI/CD (неделя 10)
4. REST API на FastAPI (неделя 11)
5. Веб-дашборд на Streamlit (неделя 12)
6. Юнит- и интеграционное тестирование (неделя 13)
7. Документация и контейнеризация (неделя 14)
8. Подготовка к онлайн-защите проекта (неделя 15)

Дополнительно реализован этический модуль с авторской классификацией рисков, выходящий за рамки базового задания и составляющий научную новизну работы.

\newpage

# Неделя 8. Масштабируемая обработка данных

## Задание

- Использовать Spark для масштабируемой обработки больших данных
- Сравнить с классическим pandas-подходом

## Что реализовано

Реализован параллельный ETL-пайплайн на PySpark, работающий совместно с базовым pandas-вариантом.

### Структура модуля

```
src/spark/
├── __init__.py
├── etl_spark.py    # PySpark DataFrame API
└── benchmark.py    # сравнение pandas vs Spark
```

### Ключевые функции

| Функция | Назначение |
|---|---|
| `get_spark_session()` | Создаёт SparkSession для работы с DataFrame |
| `extract_spark()` | Чтение CSV через Spark |
| `transform_spark()` | Преобразования: трим строк, бинаризация target и sex |
| `load_spark()` | Запись в PostgreSQL через JDBC |
| `run_spark_pipeline()` | Полный пайплайн извлечения и загрузки |
| `benchmark_pandas()` | Замер времени и памяти при pandas-обработке |
| `benchmark_spark()` | Замер времени и памяти при Spark-обработке |
| `run_benchmark()` | Сравнительный бенчмарк с разными размерами данных |

### Технологии

- **PySpark 3.5.0** — DataFrame API
- **psutil 5.9.8** — мониторинг CPU и памяти
- **OpenJDK 17** — runtime для Spark (внутри контейнера `Dockerfile.spark`)
- **JDBC** — подключение Spark к PostgreSQL

### Результаты бенчмарка на UCI Adult (48 842 записи)

| Подход | Время | Память |
|---|---|---|
| pandas | ~2 сек | низкая |
| Spark | ~12 сек | выше (JVM startup) |

**Вывод:** на малых датасетах pandas быстрее за счёт отсутствия JVM-инициализации. Архитектурно Spark готов к масштабированию на десятки миллионов строк через тот же JDBC-интерфейс к PostgreSQL.

\newpage

# Неделя 9. Интеграция ML-модуля

## Задание

- Реализовать ML-модуль
- Обеспечить переобучение модели

## Что реализовано

ML-модуль состоит из трёх классов в директории `src/ml/`:

### `BiasAwareModel` — главный класс модели

Полный пайплайн от загрузки данных до сохранения модели и логирования:

| Метод | Описание |
|---|---|
| `load_data()` | Чтение очищенных данных из таблицы `clean_data` |
| `prepare_features()` | LabelEncoder для категорий, отделение sensitive features |
| `split_data()` | train/test split (70/30) |
| `train()` | Обучение `RandomForestClassifier` |
| `evaluate()` | Расчёт accuracy, precision, recall, F1, AUC-ROC |
| `save_model()` | Сериализация модели в `.pkl` |
| `run_full_pipeline()` | Запуск всего цикла + логирование в MLflow |

### Гиперпараметры модели

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
```

### Результаты модели на UCI Adult Census Income

![Метрики модели](screenshots/02_ml_model.png)

| Метрика | Значение |
|---|---|
| Accuracy | **0.8608** |
| Precision | 0.7794 |
| Recall | 0.6150 |
| F1-Score | 0.6875 |
| AUC-ROC | **0.9117** |

**Топ-5 признаков по важности:**
1. `capital_gain` — 15%
2. `relationship` — 14% (прокси для пола)
3. `education_num` — 13%
4. `marital_status` — 10% (прокси для пола)
5. `age` — 10%

### Переобучение модели

Реализовано через эндпоинт `POST /api/train`. Принимает гиперпараметры, заново обучает модель, сохраняет новый run в MLflow с уникальным `run_id`. Это даёт возможность сравнения версий моделей.

\newpage

# Неделя 10. Инженерия ИИ (MLOps)

## Задание

- Версионирование данных и моделей
- Автоматизация экспериментов
- Описание CI/CD

## Что реализовано

### MLflow — учёт экспериментов

Модуль `src/mlops/tracking.py` содержит обёртки для логирования каждого обучения модели.

| Функция | Назначение |
|---|---|
| `setup_mlflow()` | Инициализация tracking-бекенда в `./mlruns/` |
| `compute_dataset_hash()` | SHA256-хэш датасета — версионирование данных |
| `log_run()` | Контекст-менеджер для одного MLflow run |
| `log_bias_metrics()` | Запись DI / DPD / EOD по каждому атрибуту |
| `log_privacy_metrics()` | Запись baseline vs DP-метрик |

### Что логируется при каждом обучении

- **Параметры:** n_estimators, max_depth, test_size, random_state, dataset_hash
- **Метрики:** accuracy, precision, recall, f1, auc_roc, DI/DPD/EOD по группам
- **Артефакты:** сериализованная модель (sklearn flavor)
- **Теги:** dataset_name, dataset_hash, sensitive_features, dp_enabled

### CI/CD на GitHub Actions

Конфиг — `.github/workflows/ci.yml`. Запускается на каждый push и pull request.

**Три параллельных job:**

#### Job 1: `lint` — статический анализ кода
- ruff — поиск ошибок
- black — проверка форматирования

#### Job 2: `test` — автоматическое тестирование
- Поднимается контейнер `postgres:16` как сервис
- Устанавливаются зависимости из `requirements.txt`
- Запускаются 60 тестов через `pytest --cov=src --cov-report=xml`
- Coverage report сохраняется как артефакт сборки

#### Job 3: `docker-build` — проверка сборки образов
- Сборка основного `Dockerfile`
- Сборка `Dockerfile.spark` (опционально)

### Документация процесса

Процесс MLOps описан в `docs/05_MLOps.md` и включает:
- Политику версионирования данных через CSV-хэш
- Model registry в MLflow
- Runbook ретренинга модели
- Политику review этики (Model Card → MLflow artifact)

\newpage

# Неделя 11. API и интеграция

## Задание

- Реализовать REST API для аналитики
- Подготовить документацию (Swagger)

## Что реализовано

### FastAPI-сервис — `src/api/main.py`

Реализованы 14 эндпоинтов, сгруппированных по категориям:

![Swagger UI с полным списком эндпоинтов](screenshots/08_swagger.png)

### Категории эндпоинтов

#### Health (2)
- `GET /` — корень
- `GET /health` — проверка соединения с БД

#### Data (4)
- `POST /api/upload` — загрузка CSV
- `POST /api/process` — запуск ETL
- `GET /api/data` — превью данных
- `GET /api/stats` — статистика

#### ML (3)
- `POST /api/train` — обучение модели
- `GET /api/metrics` — метрики последней модели
- `POST /api/predict` — предсказание для одной записи + SHAP-объяснение

#### Bias (2)
- `GET /api/bias` — отчёт о дискриминации (DI / DPD / EOD)
- `POST /api/debias` — митигация через ThresholdOptimizer

#### Explainability (1)
- `GET /api/shap` — глобальная важность признаков

#### Ethics (4) — **новый функционал**
- `GET /api/audit` — журнал предсказаний
- `POST /api/privacy/train-dp` — обучение с Differential Privacy
- `GET /api/privacy/compare` — сравнение baseline vs DP
- `GET /api/risk-score` — интегральная оценка этического риска

#### Pipeline (1)
- `POST /api/pipeline` — полный конвейер за один вызов

### Технологии

- **FastAPI 0.109** — современный async-фреймворк
- **uvicorn 0.27** — ASGI-сервер
- **Pydantic** — валидация входных данных
- **Swagger UI** — интерактивная документация (автогенерация)

### Особенности

- Автогенерация Swagger UI на `/docs`
- Валидация запросов через Pydantic-схемы
- Логирование каждого `/api/predict` в audit_log
- CORS-настройки для интеграции со Streamlit

\newpage

# Неделя 12. Визуализация и UI

## Задание

- Реализовать пользовательский интерфейс
- Подключить аналитические модули

## Что реализовано

Полнофункциональный веб-дашборд на **Streamlit 1.31** в файле `src/dashboard/app.py`. Темная тема, кастомный CSS, 7 разделов в боковой навигации.

### Раздел 1: Data Overview — обзор датасета

![Data Overview](screenshots/01_data_overview.png)

Распределения признаков, корреляции, статистика по UCI Adult Census Income.

\newpage

### Раздел 2: ML Model — метрики и важность признаков

![ML Model](screenshots/02_ml_model.png)

KPI модели (accuracy, precision, recall, f1, AUC), Top-15 Feature Importance, confusion matrix, ROC-кривая.

\newpage

### Раздел 3: Bias Detection — обнаружение дискриминации

![Bias Detection](screenshots/03_bias_detection.png)

Расчёт трёх метрик справедливости через **fairlearn**:

- **Disparate Impact = 0.3343** — модель в 3 раза реже даёт позитивное предсказание женщинам
- **DP Difference = 0.1665** — разница в 17 процентных пунктов
- **EO Difference = 0.0763** — разница точности между группами в норме

Визуализация **Selection Rate** по группам наглядно показывает нарушение правила 4/5.

\newpage

### Раздел 4: Debiasing — митигация дискриминации

![Debiasing](screenshots/04_debiasing.png)

**ThresholdOptimizer** из fairlearn подбирает разные пороги классификации для разных групп. После применения **DI поднимается с 0.33 до ~0.78** — практически достигая порога справедливости (0.8).

\newpage

### Раздел 5: SHAP Analysis — объяснимость модели

![SHAP Analysis](screenshots/05_shap_analysis.png)

Раскладывает каждое предсказание на вклад каждого признака. Используется **SHAP TreeExplainer** — точный алгоритм для tree-based моделей.

**Красные столбики** — sensitive attributes. Видно, что `relationship` и `marital_status` (прокси для пола) имеют высокую важность — это **косвенная дискриминация** (proxy discrimination).

\newpage

### Раздел 6: Before / After — сравнение до и после митигации

![Before / After](screenshots/06_before_after.png)

Сравнение метрик модели и метрик справедливости до и после применения ThresholdOptimizer.

\newpage

### Раздел 7: Ethical Assessment — авторская оценка ⭐

![Ethical Assessment](screenshots/07_ethical_assessment.png)

**Главный артефакт работы.** Авторская классификация рисков ИИ-системы по четырём категориям с интегральной оценкой и маппингом на EU AI Act.

**Результаты на текущей модели:**

| Категория | Скор | Уровень |
|---|---|---|
| Privacy | 70 / 100 | high |
| Discrimination | 84 / 100 | unacceptable |
| Opacity | 0 / 100 | minimal (после SHAP) |
| Accountability | 40 / 100 | limited |
| **Интегральный риск-скор** | **64.8 / 100** | **HIGH** |

**Классификация EU AI Act:** **High Risk** — обязательны conformity assessment, документация, human oversight.

\newpage

# Неделя 13. Тестирование и качество ПО

## Задание

- Реализовать unit/integration тесты
- Проверить устойчивость системы

## Что реализовано

### Структура тестов

```
tests/
├── conftest.py                       # общие fixtures
├── unit/                             # юнит-тесты (50 шт.)
│   ├── test_audit.py
│   ├── test_bias_detector.py
│   ├── test_cleaner.py
│   ├── test_etl_transform.py
│   ├── test_explainer.py
│   ├── test_privacy.py
│   ├── test_risk_classifier.py
│   └── test_tracking.py
└── integration/                      # интеграционные тесты (10 шт.)
    ├── test_api_health.py
    ├── test_api_predict.py
    └── test_api_ethics.py
```

### Конфигурация — `pytest.ini`

```ini
[pytest]
testpaths = tests
python_files = test_*.py
markers =
    unit: быстрые юнит-тесты без БД и сети
    integration: интеграционные тесты (FastAPI, БД)
    slow: длительные тесты (Spark, обучение моделей)
addopts =
    --cov=src
    --cov-report=term-missing
    --cov-report=xml
    --cov-fail-under=50
asyncio_mode = auto
```

### Результаты прогона

```
======================== 60 passed in 4.47s =========================
Required test coverage of 50% reached. Total coverage: 55.04%
```

### Покрытие по модулям

| Модуль | Покрытие |
|---|---|
| `src/ml/explainer.py` | 96% |
| `src/ethics/risk_classifier.py` | 80% |
| `src/ethics/audit.py` | 79% |
| `src/mlops/tracking.py` | 74% |
| `src/ethics/privacy.py` | 72% |
| `src/ml/bias_detector.py` | 71% |
| `src/cleaning/cleaner.py` | 66% |
| `src/etl/pipeline.py` | 40% |
| **TOTAL** | **55.04%** |

### Технологии тестирования

- **pytest 8.0** — основной фреймворк
- **pytest-cov** — измерение покрытия
- **pytest-asyncio** — для async-эндпоинтов
- **httpx** — клиент для тестирования FastAPI

\newpage

# Неделя 14. Документация и деплой

## Задание

- Подготовить техническую документацию
- Контейнеризировать проект

## Что реализовано

### Документация

В директории `docs/` подготовлено 8 документов:

| Файл | Содержание |
|---|---|
| `01_SRS.md` | Software Requirements Specification |
| `02_UseCase.md` | Диаграммы вариантов использования (Mermaid) |
| `03_Architecture.md` | C4-схема архитектуры |
| `04_DataModel.md` | ER-диаграмма + обоснование PostgreSQL |
| `05_MLOps.md` | Процесс MLOps + CI/CD runbook |
| `06_EthicalRisks.md` | Описание авторской классификации рисков |
| `model_card.md` | Model Card (стандарт Mitchell et al. 2019) |
| `datasheet.md` | Datasheet for Datasets (Gebru et al. 2021) |

### Контейнеризация

Реализованы три Docker-образа:

#### `Dockerfile` — основной образ
```dockerfile
FROM python:3.11-slim
RUN apt-get install -y gcc g++ libpq-dev git default-jre-headless
RUN pip install --upgrade pip setuptools wheel
COPY requirements.txt .
RUN pip install --prefer-binary -r requirements.txt
COPY . .
EXPOSE 8000 8501
```

Образ собран и проверен (5.04–5.37 GB, в зависимости от сервиса).

#### `Dockerfile.spark` — для PySpark-бенчмарка
Содержит OpenJDK 17 для запуска Spark-задач.

#### `docker-compose.yml` — оркестрация
Сервисы:
- **db** — PostgreSQL 16 с volume для данных
- **init** — запуск ETL и обучения (выполняется один раз)
- **api** — FastAPI на порту 8000
- **dashboard** — Streamlit на порту 8501
- **mlflow** — MLflow UI (опциональный, profile=mlops)
- **spark-bench** — Spark-бенчмарк (profile=benchmark)

### Запуск проекта одной командой

```bash
docker compose up
```

После запуска доступно:
- http://localhost:8501 — Streamlit Dashboard
- http://localhost:8000/docs — Swagger UI
- http://localhost:5000 — MLflow UI (с profile=mlops)

### README

Корневой `README.md` содержит:
- Описание проекта и связь с дисциплиной
- Бейджи технологий
- Quick Start (Docker + локально)
- Описание архитектуры
- Структуру проекта
- Список API-эндпоинтов
- Инструкции по запуску каждого компонента

\newpage

# Неделя 15. Онлайн-защита проекта

## Задание

- Демонстрация работы системы
- Защита архитектурных решений

## Подготовка к защите

Для онлайн-защиты подготовлены следующие материалы:

### Текстовые материалы

| Файл | Назначение |
|---|---|
| `docs/PRESENTATION_SPEECH.md` | Полный текст речи (20 минут) |
| `docs/PRESENTATION_SPEECH_SHORT.md` | Сжатая версия речи (10 минут) |
| `docs/PRESENTATION_DEMO.md` | Полный сценарий демонстрации |
| `docs/PRESENTATION_DEMO_SHORT.md` | Сжатый сценарий (5 минут демо) |
| `docs/PRESENTATION_QA.md` | 25 возможных вопросов с ответами |
| `docs/CHEAT_SHEET.md` | Финальная шпаргалка для конвертации в PDF |

### Автоматизация подготовки

Скрипт `scripts/prepare_demo.sh` за 5 минут поднимает полный демо-стенд:
1. Проверка Docker
2. Очистка старых контейнеров
3. Сборка образов
4. Запуск стека
5. Ожидание готовности всех сервисов
6. Smoke-проверка эндпоинтов

### Сценарий демонстрации

| # | Время | Экран | Цель |
|---|---|---|---|
| 1 | 0:30 | ML Model | Показать качество модели |
| 2 | 1:30 | Bias Detection | Продемонстрировать обнаружение дискриминации |
| 3 | 2:15 | SHAP Analysis | Показать объяснимость и proxy-дискриминацию |
| 4 | 3:00 | Ethical Assessment | Главный артефакт — авторская классификация рисков |
| 5 | 5:00 | Swagger | Применить Differential Privacy |
| 6 | 6:30 | Risk Score | Показать снижение скора после митигации |

### Ключевые цифры для демонстрации

| Цифра | Значение |
|---|---|
| Записей в датасете | 48 842 |
| Accuracy модели | 0.8608 |
| AUC-ROC | 0.9117 |
| Disparate Impact (sex) | 0.3343 |
| Disparate Impact (race) | 0.1571 |
| Интегральный риск-скор | 64.8 / 100 |
| Класс EU AI Act | High Risk |
| Тестов | 60 |
| Покрытие тестами | 55% |

\newpage

# Дополнение: Этический модуль (научная новизна)

## Что выходит за рамки базового задания

Помимо требований СРМ реализован **этический модуль** в директории `src/ethics/`, представляющий научную новизну работы и связанный с темой будущей магистерской диссертации.

### Структура

```
src/ethics/
├── __init__.py
├── audit.py             # Audit Logger
├── privacy.py           # Differential Privacy
└── risk_classifier.py   # Авторская классификация рисков
```

### 1. Авторская классификация рисков

Класс `EthicalRiskAssessor` в `risk_classifier.py` оценивает ML-систему по четырём категориям:

| Категория | Что измеряет | Ключевая зависимость |
|---|---|---|
| **Privacy** | Риск утечки данных | Используется ли DP, какой ε |
| **Discrimination** | Уровень дискриминации | DI / DPD / EOD по sensitive features |
| **Opacity** | Непрозрачность решений | Запущен ли SHAP, доля влияния sensitive |
| **Accountability** | Подотчётность | Количество записей в audit log |

**Каждая категория** оценивается баллом 0–100 (выше — хуже).

**Интегральный скор** = взвешенное среднее с весами:
- Privacy: 0.25
- Discrimination: 0.30
- Opacity: 0.20
- Accountability: 0.25

**Маппинг на EU AI Act:**

| Балл | Уровень |
|---|---|
| 0–25 | Minimal |
| 25–50 | Limited |
| 50–75 | High |
| 75–100 | Unacceptable |

### 2. Audit Logger

Класс `AuditLogger` логирует каждое предсказание в таблицу `audit_log` PostgreSQL. Сохраняется:

- timestamp
- endpoint
- input_hash (SHA256 — приватность входных данных)
- prediction
- probability
- sensitive_attrs
- model_version

### 3. Differential Privacy

Класс `DifferentialPrivacyModel` оборачивает RandomForest из библиотеки **diffprivlib (IBM)** и обучает модель с математической гарантией приватности (ε-DP).

**Демонстрация trade-off:** при ε=1.0 accuracy падает с 0.86 до 0.75, но Privacy score снижается с 70 до 15, а интегральный риск-скор — с 68.8 до 55.0.

### Эндпоинты для этического модуля

- `GET /api/audit?limit=N` — выборка журнала
- `POST /api/privacy/train-dp?epsilon=N` — обучение с DP
- `GET /api/privacy/compare` — сравнение baseline vs DP
- `GET /api/risk-score` — интегральная оценка

### Стандартные академические артефакты

- **Model Card** (`docs/model_card.md`) — стандарт Mitchell et al. 2019
- **Datasheet for Datasets** (`docs/datasheet.md`) — стандарт Gebru et al. 2021
- **Описание классификации рисков** (`docs/06_EthicalRisks.md`) — связь с EU AI Act, OECD, UNESCO

\newpage

# Заключение

## Итоги выполнения СРМ (РК2)

Все недели плана с 8 по 15 закрыты:

| Неделя | Артефакт | Статус |
|---|---|---|
| 8 | Spark ETL + бенчмарк | ✅ |
| 9 | ML-модуль с переобучением | ✅ |
| 10 | MLflow + GitHub Actions CI | ✅ |
| 11 | FastAPI с Swagger (14 эндпоинтов) | ✅ |
| 12 | Streamlit Dashboard (7 разделов) | ✅ |
| 13 | 60 тестов, покрытие 55% | ✅ |
| 14 | Документация + Docker | ✅ |
| 15 | Подготовка к защите | ✅ |

## Дополнительно реализовано

- Этический модуль с авторской классификацией рисков
- 4 эндпоинта Ethics API (audit / privacy / risk-score)
- Раздел «Ethical Assessment» в дашборде
- Model Card и Datasheet
- 6 файлов документации для онлайн-защиты

## Технологический стек

**Языки и платформы:** Python 3.11, PostgreSQL 16

**Backend:** FastAPI, uvicorn, SQLAlchemy, Pydantic

**Frontend:** Streamlit, Plotly, matplotlib, seaborn

**ML / Big Data:** scikit-learn, fairlearn, SHAP, diffprivlib, MLflow, PySpark

**DevOps:** Docker, Docker Compose, GitHub Actions, pytest, ruff, black

## Соответствие теме магистерской диссертации

Проект является прототипом к магистерской диссертации на тему «Этические аспекты использования искусственного интеллекта в анализе больших данных». Все четыре ключевых этических риска (приватность, дискриминация, непрозрачность, подотчётность), выделенные в научно-исследовательской работе магистранта, имеют программную реализацию и количественную оценку в рамках разработанного прототипа.

---

**Магистрант:** Сұлтанов Е.Б.

**Дата:** 2026 г.
