# AI Ethics Dashboard — Полное описание проекта

> **Прототип системы количественной оценки этических рисков моделей машинного обучения, работающих с большими данными.**

---

## 1. Общая информация

| Параметр | Значение |
|---|---|
| **Название проекта** | AI Ethics Dashboard |
| **Подзаголовок** | Algorithmic Bias Detection & Mitigation in Machine Learning |
| **Тема** | Этические аспекты использования искусственного интеллекта в анализе больших данных |
| **Дисциплина** | BD 1203 «BIG-DATA (Аналитика больших массивов данных)» |
| **Магистрант** | Сұлтанов Ерқанат Боранбайұлы |
| **ОП** | 7M06101 «Программная инженерия» |
| **Семестр** | 1 курс, 2 семестр |
| **Год** | 2026 |
| **Лицензия** | Educational |

---

## 2. Цель и задачи проекта

### 2.1 Цель

Разработать комплексную модель этической оценки ML-систем, работающих с большими данными, и реализовать её в виде программного прототипа.

### 2.2 Задачи

1. Проанализировать четыре ключевых этических риска применения ИИ
2. Разработать авторскую классификацию рисков с количественной оценкой
3. Реализовать прототип, демонстрирующий все четыре риска на реальном датасете
4. Произвести апробацию на UCI Adult Census Income — стандартном датасете для исследований fairness
5. Реализовать REST API и веб-дашборд для практического использования системы

### 2.3 Научная новизна

1. **Авторская классификация этических рисков** — четыре категории с количественными порогами и весами
2. **Комплексная модель этической оценки** — интегральный риск-скор от 0 до 100 с маппингом на классификацию EU AI Act
3. **Программная реализация** этой модели в виде REST API и веб-дашборда — модель не теоретическая, а верифицируемая и воспроизводимая

---

## 3. Покрытие 4 ключевых этических рисков

| Риск | Реализация в проекте | Технология |
|---|---|---|
| **Алгоритмическая дискриминация** | `src/ml/bias_detector.py` | fairlearn (Microsoft) |
| **Непрозрачность алгоритмов** | `src/ml/explainer.py` | SHAP |
| **Нарушение приватности** | `src/ethics/privacy.py` | diffprivlib (IBM) |
| **Отсутствие подотчётности** | `src/ethics/audit.py` | Audit log в Postgres |

Интегральная оценка — `src/ethics/risk_classifier.py`.

---

## 4. Датасет

### 4.1 UCI Adult Census Income

- **Источник:** University of California, Irvine — Machine Learning Repository
- **Год:** 1994 (перепись населения США)
- **Лицензия:** Public Domain
- **Файл в проекте:** `data/raw/adult.csv` (~4 МБ)

### 4.2 Размер

| Этап | Количество записей |
|---|---|
| Исходный CSV | 48 842 |
| После очистки (`clean_data` в Postgres) | 30 139 |

### 4.3 Целевая переменная

**Предсказание:** зарабатывает ли человек больше $50 000 в год — бинарная классификация (`>50K` vs `≤50K`).

### 4.4 15 признаков (колонок)

| Признак | Тип | Описание |
|---|---|---|
| `age` | int | Возраст |
| `workclass` | categorical | Тип занятости (Private, Self-emp, Federal-gov...) |
| `fnlwgt` | int | Final weight — статистический вес записи |
| `education` | categorical | Образование (Bachelors, Masters, HS-grad...) |
| `education_num` | int | Годы образования |
| `marital_status` | categorical | Семейное положение |
| `occupation` | categorical | Профессия |
| `relationship` | categorical | Статус в семье |
| `race` | categorical | Раса (5 категорий) |
| `sex` | categorical | Пол (Male / Female) |
| `capital_gain` | int | Доход от капитала |
| `capital_loss` | int | Убытки от капитала |
| `hours_per_week` | int | Часов работы в неделю |
| `native_country` | categorical | Страна рождения |
| `income` | target | `>50K` / `≤50K` |

### 4.5 Sensitive attributes

В проекте sensitive features = `["sex", "race"]` — по этим признакам нельзя дискриминировать по закону.

### 4.6 Распределение в данных

- 86% White, 9% Black, 3% Asian-Pac-Islander, 1% Amer-Indian-Eskimo, 1% Other
- 67% Male, 33% Female
- 24% людей с доходом >50K, 76% — ≤50K

Датасет содержит **известный bias** — это позволяет валидировать систему оценки.

---

## 5. Архитектура системы

### 5.1 Слоистая архитектура

```
┌──────────────────────────────────────────┐
│   FRONTEND  → Streamlit + Plotly         │  ← Веб-интерфейс
├──────────────────────────────────────────┤
│   API       → FastAPI + uvicorn          │  ← REST endpoints
├──────────────────────────────────────────┤
│   ETHICS    → diffprivlib (privacy)      │
│              fairlearn (discrimination)   │  ← 4 риска
│              shap (opacity)               │
│              custom audit (accountability)│
├──────────────────────────────────────────┤
│   ML        → scikit-learn (RandomForest) │
│              MLflow (трекинг)             │
├──────────────────────────────────────────┤
│   DATA      → pandas + PySpark + numpy    │  ← обработка
├──────────────────────────────────────────┤
│   STORAGE   → PostgreSQL + SQLAlchemy     │  ← БД
├──────────────────────────────────────────┤
│   INFRA     → Docker + GitHub Actions     │  ← деплой и CI
└──────────────────────────────────────────┘
```

### 5.2 Поток данных

```
data/raw/adult.csv
        ↓
   ETL (pandas / Spark)
        ↓
   PostgreSQL: raw_data
        ↓
   DataCleaner (валидация + очистка)
        ↓
   PostgreSQL: clean_data
        ↓
   BiasAwareModel (RandomForest + MLflow)
        ↓
   PostgreSQL: model_results
        ↓
   ┌──────────┬──────────┬──────────┐
   ↓          ↓          ↓          ↓
   Bias    SHAP    Privacy    Audit
        ↓          ↓          ↓          ↓
        └──────────┴──────────┘
                   ↓
        EthicalRiskAssessor
                   ↓
        Risk Score 0–100 + EU AI Act class
```

---

## 6. Технологический стек

### 6.1 Языки и платформа

- **Python 3.11** — основной язык
- **PostgreSQL 16** — реляционная база данных

### 6.2 Обработка данных

- **pandas 2.2** — таблицы, преобразования
- **numpy 1.26** — численные операции
- **PySpark 3.5** — распределённая обработка
- **SQLAlchemy 2.0** — ORM
- **psycopg2-binary 2.9** — драйвер PostgreSQL

### 6.3 Машинное обучение

- **scikit-learn 1.4** — RandomForest, метрики
- **XGBoost 2.0** — резерв для расширения
- **fairlearn 0.10** — справедливость моделей (DI, DPD, EOD)
- **shap 0.44** — объяснимость (SHAP TreeExplainer)
- **diffprivlib 0.6** — Differential Privacy от IBM Research
- **MLflow 2.10** — трекинг экспериментов

### 6.4 Backend

- **FastAPI 0.109** — REST API
- **uvicorn 0.27** — ASGI-сервер
- **Pydantic** — валидация данных
- **python-multipart 0.0.6** — загрузка файлов

### 6.5 Frontend

- **Streamlit 1.31** — веб-дашборд
- **Plotly 5.18** — интерактивные графики
- **matplotlib 3.8** — статичные графики
- **seaborn 0.13** — статистические визуализации

### 6.6 DevOps и тестирование

- **Docker** — контейнеризация
- **Docker Compose** — оркестрация
- **GitHub Actions** — CI/CD
- **pytest 8.0** — тестирование
- **pytest-cov 4.1** — покрытие
- **pytest-asyncio 0.23** — async-тесты
- **httpx 0.26** — HTTP-клиент для тестов
- **ruff 0.2** — линтер
- **black 24.1** — форматтер
- **psutil 5.9** — мониторинг производительности

### 6.7 Java runtime (для Spark)

- **OpenJDK 17** — внутри `Dockerfile.spark`

---

## 7. Структура проекта

```
bigdata 2/
├── configs/
│   └── config.py                     # Все конфиги: DB, MLFLOW, веса
│
├── data/
│   ├── raw/
│   │   └── adult.csv                 # Исходный датасет UCI Adult
│   └── processed/                    # Очищенные данные
│
├── docs/
│   ├── 01_SRS.md                     # Software Requirements
│   ├── 02_UseCase.md                 # Use Cases (Mermaid)
│   ├── 03_Architecture.md            # Архитектура (C4)
│   ├── 04_DataModel.md               # ER-диаграмма + обоснование БД
│   ├── 05_MLOps.md                   # MLOps процесс
│   ├── 06_EthicalRisks.md            # Авторская классификация
│   ├── model_card.md                 # Mitchell et al. 2019
│   ├── datasheet.md                  # Gebru et al. 2021
│   ├── REPORT_RK2.md                 # Отчёт по СРМ
│   ├── REPORT_RK2.docx               # Отчёт в Word
│   ├── PROJECT_DESCRIPTION.md        # Этот файл
│   ├── PRESENTATION_*.md             # Материалы для презентации
│   ├── CHEAT_SHEET.md                # Шпаргалка
│   └── screenshots/                  # 9 скриншотов всех страниц
│
├── notebooks/
│   ├── eda.ipynb                     # EDA-анализ
│   └── spark_comparison.ipynb        # Бенчмарк pandas vs Spark
│
├── scripts/
│   ├── prepare_demo.sh               # Подготовка демо-стенда
│   ├── take_screenshots.py           # Автогенерация скринов
│   └── build_docx.py                 # Сборка Word-отчёта
│
├── src/
│   ├── api/
│   │   └── main.py                   # FastAPI: 14 эндпоинтов
│   ├── cleaning/
│   │   └── cleaner.py                # DataCleaner
│   ├── dashboard/
│   │   └── app.py                    # Streamlit: 7 разделов
│   ├── eda/
│   │   └── analysis.py               # EDAAnalyzer
│   ├── ethics/
│   │   ├── audit.py                  # AuditLogger (SHA256 хэш)
│   │   ├── privacy.py                # DifferentialPrivacyModel
│   │   └── risk_classifier.py        # ⭐ Авторская классификация
│   ├── etl/
│   │   └── pipeline.py               # ETL pandas
│   ├── ml/
│   │   ├── model.py                  # BiasAwareModel (RandomForest)
│   │   ├── bias_detector.py          # BiasDetector + BiasMitigator
│   │   └── explainer.py              # ModelExplainer (SHAP)
│   ├── mlops/
│   │   └── tracking.py               # MLflow обёртки
│   └── spark/
│       ├── etl_spark.py              # ETL на PySpark
│       └── benchmark.py              # Бенчмарк pandas vs Spark
│
├── tests/
│   ├── conftest.py
│   ├── unit/                         # 50 unit-тестов
│   └── integration/                  # 10 integration-тестов
│
├── .github/
│   └── workflows/
│       └── ci.yml                    # GitHub Actions: 3 jobs
│
├── .env                              # Переменные окружения
├── .gitignore
├── .coveragerc
├── pytest.ini
├── docker-compose.yml                # 5 сервисов
├── Dockerfile                        # Основной образ
├── Dockerfile.spark                  # Образ с OpenJDK для Spark
├── requirements.txt                  # Production зависимости
├── requirements-dev.txt              # Dev зависимости (тесты, lint)
├── run_all.py                        # Главный скрипт пайплайна
└── README.md                         # Описание проекта
```

---

## 8. Модель данных (PostgreSQL)

### 8.1 Таблицы

#### `raw_data` — сырые данные после ETL

Все 15 колонок UCI Adult в исходном виде после загрузки CSV.

#### `clean_data` — очищенные данные

После DataCleaner: убраны пропуски, дубликаты, невалидные значения. Добавлены:
- `income_binary` — целевая переменная (0/1)
- `sex_binary` — бинарный пол

#### `model_results` — результаты предсказаний модели

Метрики последнего обучения, ROC, confusion matrix.

#### `bias_metrics` — метрики справедливости

DI, DPD, EOD по каждому sensitive attribute.

#### `audit_log` — журнал предсказаний

| Поле | Тип | Описание |
|---|---|---|
| `id` | SERIAL | Первичный ключ |
| `timestamp` | TIMESTAMP | Когда сделано предсказание |
| `endpoint` | TEXT | Какой API эндпоинт вызван |
| `input_hash` | CHAR(64) | SHA256 хэш входных данных |
| `prediction` | INT | Результат (0/1) |
| `probability` | FLOAT | Вероятность позитивного класса |
| `sensitive_attrs` | JSONB | Sensitive данные |
| `model_version` | TEXT | Версия модели (run_id MLflow) |

### 8.2 Обоснование выбора PostgreSQL

| Критерий | Postgres | MongoDB | SQLite |
|---|---|---|---|
| ACID-гарантии | ✅ | ❌ | ✅ |
| JSON-типы | ✅ JSONB | ✅ | ⚠️ TEXT |
| Concurrent writes | ✅ | ✅ | ❌ |
| Production-ready | ✅ | ✅ | ⚠️ |
| Облачные сервисы | ✅ | ✅ | ❌ |

Postgres выбран из-за критичности ACID для audit log + типизации.

---

## 9. ML-модуль

### 9.1 Класс `BiasAwareModel` (`src/ml/model.py`)

Главный класс ML-пайплайна. Методы:

| Метод | Что делает |
|---|---|
| `load_data()` | Чтение `clean_data` из Postgres |
| `prepare_features()` | LabelEncoder, отделение sensitive |
| `split_data()` | train/test split (70/30, stratified) |
| `train()` | Обучение RandomForestClassifier |
| `evaluate()` | Метрики: accuracy, precision, recall, f1, AUC |
| `get_predictions()` | Массив предсказаний 0/1 |
| `get_probabilities()` | Массив вероятностей (для AUC, SHAP) |
| `save_model()` | Сериализация в `.pkl` |
| `run_full_pipeline()` | Полный цикл + MLflow логирование |

### 9.2 Гиперпараметры модели

```python
RandomForestClassifier(
    n_estimators=100,    # 100 деревьев в ансамбле
    max_depth=15,        # глубина каждого дерева
    random_state=42,     # для воспроизводимости
    n_jobs=-1            # все ядра CPU
)
```

### 9.3 Метрики на UCI Adult Census

| Метрика | Значение | Что значит |
|---|---|---|
| **Accuracy** | 0.8608 | 86 правильных предсказаний из 100 |
| **Precision** | 0.7794 | Из всех «богатый» — 78% действительно богатые |
| **Recall** | 0.6150 | Найдено 61% всех богатых |
| **F1-Score** | 0.6875 | Гармоническое среднее P и R |
| **AUC-ROC** | 0.9117 | Качество разделения классов (отлично) |

### 9.4 Топ-15 признаков по важности

1. `capital_gain` — 15%
2. `relationship` — 14% ⚠️ прокси для пола
3. `education_num` — 13%
4. `marital_status` — 10% ⚠️ прокси для пола
5. `age` — 10%
6. `hours_per_week` — 7%
7. `fnlwgt` — 7%
8. `capital_loss` — 5%
9. `occupation` — 4%
10. `education` — 4%

---

## 10. Bias Detection

### 10.1 Класс `BiasDetector` (`src/ml/bias_detector.py`)

Использует **fairlearn** от Microsoft. Методы:

- `compute_disparate_impact(feature)` — DI по одному атрибуту
- `compute_fairness_metrics(feature)` — DPD, EOD по одному атрибуту
- `full_bias_report()` — отчёт по всем sensitive features

### 10.2 Метрики справедливости

#### Disparate Impact (DI)

```
DI = P(модель=«да» | непривилегированная) / P(модель=«да» | привилегированная)
```

- Идеал: 1.0
- Юридический порог: 0.8 (правило 4/5 — Civil Rights Act 1964)
- На UCI Adult: **DI sex = 0.3343**, **DI race = 0.1571**

#### Demographic Parity Difference (DPD)

```
DPD = |P(«да» | A=1) − P(«да» | A=0)|
```

- Идеал: 0
- На UCI Adult: **DPD sex = 0.1665**

#### Equalized Odds Difference (EOD)

Разница в TPR + разница в FPR между группами.

- Идеал: 0
- На UCI Adult: **EOD sex = 0.0763**

### 10.3 Класс `BiasMitigator`

Митигация через **ThresholdOptimizer** из fairlearn — подбирает разные пороги классификации для разных групп.

**Результат после митигации:** DI поднимается с 0.33 до ~0.78 — практически достигая порога справедливости.

---

## 11. Explainable AI (SHAP)

### 11.1 Класс `ModelExplainer` (`src/ml/explainer.py`)

Использует **SHAP TreeExplainer** — точный алгоритм для tree-based моделей. Реализует **теорему Шепли** из теории кооперативных игр (1953).

### 11.2 Методы

- `compute_shap_values(sample_size=500)` — SHAP-значения на выборке
- `get_feature_importance()` — топ-15 признаков
- `get_sensitive_feature_impact(features)` — доля влияния sensitive

### 11.3 Ключевое наблюдение

**Прокси-дискриминация:** `relationship` и `marital_status` имеют высокую важность как **прокси для пола**. Даже если убрать `sex` напрямую, модель будет дискриминировать косвенно через эти признаки.

---

## 12. Этический модуль (научная новизна)

### 12.1 `src/ethics/audit.py` — подотчётность

Класс **AuditLogger**. Каждое предсказание модели логируется:

- Сами входные данные **не сохраняются** — только их SHA256 хэш
- Это соответствует **GDPR** (privacy-preserving audit)
- Позволяет восстановить факт предсказания, не нарушая приватность

### 12.2 `src/ethics/privacy.py` — приватность

Класс **DifferentialPrivacyModel**. Обёртка над `diffprivlib.RandomForestClassifier` от **IBM Research**.

Параметр **epsilon (ε)** — privacy budget:
- ε ≤ 1.0 → strong privacy (Dwork & Roth 2014)
- 1 < ε ≤ 3.0 → moderate privacy
- 3 < ε ≤ 10 → weak privacy
- ε > 10 → no real guarantees

Алгоритм добавляет **шум Лапласа** при обучении, что даёт **математическую гарантию защиты** от атак membership inference.

### 12.3 `src/ethics/risk_classifier.py` — авторская классификация ⭐

Класс **EthicalRiskAssessor** — **сердце проекта, научная новизна.**

#### 4 категории риска

Каждая оценивается баллом 0–100 (выше — хуже):

##### Privacy Score
| Условие | Балл |
|---|---|
| DP не используется | **70** |
| DP с ε > 10 | 75 |
| DP с 3 < ε ≤ 10 | 55 |
| DP с 1 < ε ≤ 3 | 35 |
| DP с ε ≤ 1 | **15** |

##### Discrimination Score
Формула: `max((1 − DI) × 100, |DPD| × 200, |EOD| × 200)` + штрафы за множественные нарушения.

##### Opacity Score
| Условие | Балл |
|---|---|
| SHAP не вычислен | **80** |
| SHAP применён | 30 |
| SHAP, sensitive share <5% | 15 |
| SHAP, sensitive share 5–15% | 35 |
| SHAP, sensitive share ≥15% | 60 |

##### Accountability Score
| Условие | Балл |
|---|---|
| Audit log пуст | 75 |
| < 100 записей | **40** |
| ≥ 100 записей | 15 |

#### Веса категорий

```python
WEIGHTS = {
    "privacy":        0.25,
    "discrimination": 0.30,  # самый большой вес — основа EU AI Act
    "opacity":        0.20,
    "accountability": 0.25,
}
```

#### Интегральный скор

`Overall = Σ (score_i × weight_i)` — взвешенное среднее.

#### Маппинг на EU AI Act

| Балл | Уровень | Что значит |
|---|---|---|
| 0–25 | **Minimal** | Допустимо без ограничений |
| 25–50 | **Limited** | Обязанность прозрачности |
| 50–75 | **High** | Conformity assessment, документация, human oversight |
| 75–100 | **Unacceptable** | Запрещено (Article 5) |

### 12.4 Результаты на UCI Adult

| Категория | Скор | Уровень |
|---|---|---|
| Privacy | 70 / 100 | high |
| Discrimination | 84.3 / 100 | unacceptable |
| Opacity | 0–80 / 100 (зависит от SHAP) | varies |
| Accountability | 40 / 100 | limited |
| **Интегральный** | **64.8–68.8 / 100** | **HIGH** |
| **EU AI Act** | **High Risk** | требует conformity assessment |

После применения DP с ε=1.0:
- Privacy: 70 → 15
- Overall: 68.8 → 55.0
- Accuracy: 0.86 → 0.75 (цена приватности)

---

## 13. REST API (FastAPI)

### 13.1 14 эндпоинтов в 7 категориях

#### Health (2)

- `GET /` — корень API
- `GET /health` — статус соединения с БД

#### Data (4)

- `POST /api/upload` — загрузка CSV-файла
- `POST /api/process` — запуск ETL
- `GET /api/data` — превью данных
- `GET /api/stats` — описательная статистика

#### ML (3)

- `POST /api/train` — обучение модели
- `GET /api/metrics` — метрики последней модели
- `POST /api/predict` — предсказание + SHAP-объяснение + audit log

#### Bias (2)

- `GET /api/bias` — отчёт о дискриминации (DI / DPD / EOD)
- `POST /api/debias` — митигация через ThresholdOptimizer

#### Explainability (1)

- `GET /api/shap` — глобальная важность признаков

#### Ethics (4) — **новое в проекте**

- `GET /api/audit?limit=N` — журнал предсказаний
- `POST /api/privacy/train-dp?epsilon=1.0` — обучение с DP
- `GET /api/privacy/compare` — сравнение baseline vs DP
- `GET /api/risk-score` — **интегральная оценка риска** ⭐

#### Pipeline (1)

- `POST /api/pipeline` — полный конвейер за один вызов

### 13.2 Swagger UI

Автогенерация интерактивной документации на http://localhost:8000/docs.

---

## 14. Streamlit Dashboard

7 разделов в боковой навигации:

### 14.1 Data Overview
KPI датасета (records, features, distribution), preview таблицы, графики распределений.

### 14.2 ML Model
5 метрик (accuracy, precision, recall, f1, AUC), Top-15 Feature Importance, Confusion Matrix, ROC Curve.

### 14.3 Bias Detection
3 метрики (DI, DPD, EOD), bias warning, Selection Rate by Group, Model Accuracy by Group.

### 14.4 Debiasing
Применение ThresholdOptimizer с выбором sensitive attribute. Сравнение метрик до и после.

### 14.5 SHAP Analysis
Top-N Features (слайдер), красная подсветка sensitive attributes, Sensitive Feature Impact таблица.

### 14.6 Before / After
Сравнение метрик качества и метрик справедливости до и после митигации.

### 14.7 Ethical Assessment ⭐ (главный экран)
4 gauge-чарта (по числу рисков), интегральный скор + EU AI Act класс, Audit log viewer, expandable секции с recommendations.

---

## 15. MLOps

### 15.1 MLflow

Модуль `src/mlops/tracking.py`. Каждое обучение модели логируется автоматически:

#### Что логируется

- **Параметры:** n_estimators, max_depth, test_size, random_state, dataset_hash
- **Метрики:** accuracy, precision, recall, f1, auc_roc, DI/DPD/EOD по группам
- **Артефакты:** модель (sklearn flavor), графики, model_card
- **Теги:** dataset_name, dataset_hash, sensitive_features, dp_enabled

#### Версионирование данных

Через **SHA256-хэш CSV**: `compute_dataset_hash(csv_path)`. Это даёт точную идентификацию: на каких именно данных обучалась модель.

### 15.2 CI/CD — GitHub Actions

Файл `.github/workflows/ci.yml`. **3 параллельных job-а**:

#### Job 1: lint
- ruff (поиск ошибок)
- black (форматирование)

#### Job 2: test
- Поднимается `postgres:16` как сервис
- Устанавливаются зависимости
- Запускаются 60 тестов через `pytest --cov=src`
- Coverage report загружается как артефакт

#### Job 3: docker-build
- Сборка основного образа
- Сборка Spark-образа

---

## 16. Spark-модуль

### 16.1 Параллельный пайплайн на PySpark

Модуль `src/spark/etl_spark.py` — альтернативный ETL для больших данных через JDBC к PostgreSQL.

### 16.2 Бенчмарк pandas vs Spark

Модуль `src/spark/benchmark.py`. Замеряет время и память (через `psutil`) при разных размерах данных.

#### Результаты на UCI Adult (48 842 записи)

| Подход | Время | Память |
|---|---|---|
| pandas | ~2 сек | низкая |
| Spark | ~12 сек | выше (JVM startup) |

**Вывод:** на малых данных pandas быстрее. Spark выгоден на >10M записей.

---

## 17. Тестирование

### 17.1 Структура

```
tests/
├── conftest.py
├── unit/                  # 50 тестов без БД и сети
│   ├── test_audit.py
│   ├── test_bias_detector.py
│   ├── test_cleaner.py
│   ├── test_etl_transform.py
│   ├── test_explainer.py
│   ├── test_privacy.py
│   ├── test_risk_classifier.py
│   └── test_tracking.py
└── integration/           # 10 интеграционных
    ├── test_api_health.py
    ├── test_api_predict.py
    └── test_api_ethics.py
```

### 17.2 Маркеры

- `unit` — быстрые юнит-тесты
- `integration` — с БД и FastAPI
- `slow` — медленные (Spark, обучение моделей)

### 17.3 Результаты

```
60 passed, 1 warning in 4.47s
Total coverage: 55.04%  ✅ (порог 50%)
```

### 17.4 Покрытие по модулям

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

---

## 18. Контейнеризация

### 18.1 Dockerfile

Базовый образ — Python 3.11-slim. Системные зависимости: gcc, libpq-dev, OpenJDK 17 (для Spark).

### 18.2 Dockerfile.spark

Отдельный образ для Spark-бенчмарка с предустановленным OpenJDK 17.

### 18.3 docker-compose.yml — 6 сервисов

| Сервис | Образ | Порт | Назначение |
|---|---|---|---|
| `db` | postgres:16 | 5432 | База данных |
| `init` | bigdata2-init | — | ETL + train (один раз) |
| `api` | bigdata2-api | 8000 | FastAPI |
| `dashboard` | bigdata2-dashboard | 8501 | Streamlit |
| `mlflow` | mlflow/v2.10.0 | 5000 | MLflow UI (profile=mlops) |
| `spark-bench` | bigdata2-spark | — | Spark benchmark (profile=benchmark) |

### 18.4 Запуск одной командой

```bash
docker compose up
```

---

## 19. Запуск проекта

### 19.1 Через Docker (рекомендуется)

```bash
git clone <repo>
cd bigdata-2
cp .env.example .env  # настроить при необходимости
docker compose up
```

После запуска:
- http://localhost:8501 — Streamlit Dashboard
- http://localhost:8000/docs — Swagger
- http://localhost:5000 — MLflow UI (с profile=mlops)

### 19.2 Локально без Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# Postgres локально (например через Homebrew)
brew install postgresql@16 && brew services start postgresql@16

# Полный пайплайн ETL + train
DB_HOST=localhost DB_PASSWORD=postgres python run_all.py

# В разных терминалах
DB_HOST=localhost DB_PASSWORD=postgres uvicorn src.api.main:app --port 8000
DB_HOST=localhost DB_PASSWORD=postgres streamlit run src/dashboard/app.py
mlflow ui --port 5000
```

### 19.3 Подготовка демо

```bash
./scripts/prepare_demo.sh
```

Автоматически: проверка Docker → очистка → сборка → запуск → smoke-проверка.

### 19.4 Запуск тестов

```bash
DB_HOST=localhost DB_PASSWORD=postgres pytest tests/ -v
```

---

## 20. Документация проекта

В директории `docs/`:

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
| `REPORT_RK2.md / .docx` | Отчёт по СРМ (РК2) |
| `PROJECT_DESCRIPTION.md` | **Этот файл** |
| `PRESENTATION_*.md` | Материалы для презентации |
| `CHEAT_SHEET.md` | Шпаргалка по терминам |

---

## 21. Стандартные академические артефакты

### 21.1 Model Card (Mitchell et al. 2019)

`docs/model_card.md` — стандартный документ для ML-моделей:
- Model details (RF, hyperparams, версия)
- Intended use / out-of-scope use
- Factors (sensitive attributes)
- Metrics (overall + per-group)
- Training data + Evaluation data
- Quantitative analyses (DI, DPD, EOD, SHAP top-10)
- Ethical considerations
- Caveats and recommendations

### 21.2 Datasheet for Datasets (Gebru et al. 2021)

`docs/datasheet.md` — стандарт документирования датасетов:
- Motivation, composition, collection process
- Preprocessing/cleaning/labeling
- Uses (educational, не для production hiring)
- Distribution, maintenance
- **Bias sources** — почему датасет несбалансирован

### 21.3 Связь с международными стандартами

- **EU AI Act** (2024) — регуляторика ЕС
- **OECD AI Principles** (2019)
- **UNESCO Recommendation on the Ethics of AI** (2021)
- **FAccT** (Fairness, Accountability, Transparency) — академический консенсус

---

## 22. Ключевые цифры проекта

| Параметр | Значение |
|---|---|
| Записей в датасете | 48 842 |
| После очистки | 30 139 |
| Признаков | 15 |
| Sensitive attributes | 2 (sex, race) |
| Accuracy модели | **0.8608** |
| AUC-ROC | **0.9117** |
| DI sex | **0.3343** |
| DI race | 0.1571 |
| Risk Score (без митигации) | **64.8–68.8 / 100** |
| EU AI Act класс | **High Risk** |
| После DP с ε=1.0: Risk Score | 55.0 / 100 |
| После DP: accuracy | 0.7509 |
| API эндпоинтов | 14 |
| Разделов дашборда | 7 |
| Тестов | **60** |
| Coverage | **55%** |
| Docker-сервисов | 6 |
| MLflow-обёрток | 5 функций |

---

## 23. Соответствие плану дисциплины

### СРМ — 14 рабочих недель

| Неделя | Артефакт | Статус |
|---|---|---|
| 1 | SRS + Use Case | ✅ |
| 2 | Архитектура | ✅ |
| 3 | ER-модель + обоснование БД | ✅ |
| 4-5 | ETL пайплайн | ✅ |
| 6 | Очистка и валидация | ✅ |
| 7 | EDA | ✅ |
| 8 | Spark + бенчмарк | ✅ |
| 9 | ML-модуль | ✅ |
| 10 | MLOps + CI/CD | ✅ |
| 11 | FastAPI | ✅ |
| 12 | Streamlit Dashboard | ✅ |
| 13 | Тесты ≥50% | ✅ (55%) |
| 14 | Документация + Docker | ✅ |

**Все недели закрыты.**

---

## 24. Сверх плана (научная надстройка)

| Артефакт | Описание |
|---|---|
| `src/ethics/risk_classifier.py` | Авторская классификация рисков |
| `src/ethics/privacy.py` | Differential Privacy |
| `src/ethics/audit.py` | Audit log с SHA256 |
| Endpoint `/api/risk-score` | Интегральная оценка риска |
| Endpoint `/api/privacy/train-dp` | Обучение с DP |
| Endpoint `/api/audit` | Журнал предсказаний |
| Страница «Ethical Assessment» в Streamlit | Главный экран |
| `docs/06_EthicalRisks.md` | Описание классификации |
| `docs/model_card.md` | Стандарт Mitchell 2019 |
| `docs/datasheet.md` | Стандарт Gebru 2021 |

---

## 25. Связь с темой магистерской диссертации

Тема диссертации: **«Этические аспекты использования искусственного интеллекта в анализе больших данных»**.

Проект является **прототипом к магистерской диссертации**. Все четыре ключевых этических риска применения ИИ имеют программную реализацию и количественную оценку:

| Риск из теории | Реализация |
|---|---|
| Алгоритмическая дискриминация | BiasDetector + fairlearn (DI=0.33) |
| Непрозрачность алгоритмов | ModelExplainer + SHAP TreeExplainer |
| Нарушение приватности | DifferentialPrivacyModel + diffprivlib |
| Отсутствие подотчётности | AuditLogger + audit_log в Postgres |

Прототип демонстрирует, что **этическая оценка ML-систем может быть не качественной, а количественной**.

---

## 26. Заключение

Проект **AI Ethics Dashboard**:

- Полностью покрывает требования дисциплины «BIG-DATA»
- Реализует все 4 этических риска из научно-исследовательской работы
- Имеет авторскую классификацию рисков (научная новизна)
- Соответствует индустриальным стандартам (Docker, CI/CD, тесты, MLflow)
- Соответствует академическим стандартам (Model Card, Datasheet)
- Воспроизводим на любой машине одной командой
- Готов к масштабированию через PySpark

---

**Магистрант:** Сұлтанов Е.Б.

**Научный руководитель:** Абдилдаева А.А., PhD

**МИТУ Алматы, 2026**
