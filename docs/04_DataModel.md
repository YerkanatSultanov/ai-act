# Модель данных

**Документ к проекту:** AI Ethics Dashboard
**СУБД:** PostgreSQL 16
**Способ доступа:** SQLAlchemy 2.0 + psycopg2-binary

---

## 1. ER-диаграмма

```mermaid
erDiagram
    RAW_DATA ||--o{ CLEAN_DATA : "очистка"
    CLEAN_DATA ||--o{ MODEL_RESULTS : "обучение"
    MODEL_RESULTS ||--o{ BIAS_METRICS : "оценка"
    MODEL_RESULTS ||--o{ AUDIT_LOG : "inference"

    RAW_DATA {
        bigint id PK
        int age
        text workclass
        int fnlwgt
        text education
        int education_num
        text marital_status
        text occupation
        text relationship
        text race
        text sex
        int capital_gain
        int capital_loss
        int hours_per_week
        text native_country
        text income
        int income_binary
        int sex_binary
    }

    CLEAN_DATA {
        bigint id PK
        int age
        text workclass
        int fnlwgt
        text education
        int education_num
        text marital_status
        text occupation
        text relationship
        text race
        text sex
        int capital_gain
        int capital_loss
        int hours_per_week
        text native_country
        text income
        int income_binary
        int sex_binary
    }

    MODEL_RESULTS {
        bigint id PK
        text model_version
        timestamp trained_at
        text dataset_hash
        float accuracy
        float precision_score
        float recall
        float f1
        float auc_roc
        boolean dp_enabled
        float dp_epsilon
        text mlflow_run_id
    }

    BIAS_METRICS {
        bigint id PK
        bigint model_results_id FK
        text feature
        float disparate_impact
        float dpd
        float eod
        boolean is_fair
    }

    AUDIT_LOG {
        bigint id PK
        timestamp ts
        text user_id
        text endpoint
        text input_hash
        int prediction
        float probability
        text sensitive_attrs
        text model_version
    }
```

---

## 2. Описание таблиц

### 2.1 `raw_data`
Сырые данные, загруженные из CSV. Содержит все 15 исходных колонок UCI Adult + два инженерных признака (`income_binary`, `sex_binary`), посчитанных в `transform()`.
- Пишется в режиме `if_exists='replace'`.
- Используется как входная точка для `cleaning`.

### 2.2 `clean_data`
Прошедшие валидацию и дедупликацию данные. Структура совпадает с `raw_data`.
- Источник для обучения модели и EDA.

### 2.3 `model_results`
**Опционально (для будущего расширения).** Метаданные обученных моделей, привязанные к MLflow run_id. Сейчас регистрируются в MLflow, но при необходимости можно дублировать в Postgres для SQL-запросов.

### 2.4 `bias_metrics`
**Опционально.** Историческая таблица bias-метрик по версиям моделей. Сейчас bias считается ad-hoc по запросу, можно архивировать.

### 2.5 `audit_log` ⭐ (ключевая таблица для подотчётности)

| Поле | Тип | Описание |
|---|---|---|
| `id` | BIGSERIAL PK | Авто-инкремент |
| `ts` | TIMESTAMP | Время операции (UTC) |
| `user_id` | TEXT | Идентификатор пользователя (из заголовка / ‘anonymous’) |
| `endpoint` | TEXT | Например `/api/predict` |
| `input_hash` | TEXT | SHA-256 от JSON-входа (приватность) |
| `prediction` | INT | 0 или 1 |
| `probability` | FLOAT | Вероятность класса 1 |
| `sensitive_attrs` | TEXT (JSON) | Например `{"sex":"Female","race":"Black"}` |
| `model_version` | TEXT | Версия модели (MLflow run_id или git sha) |

**Индексы:** `ts` (для time-range фильтров), `endpoint`.

---

## 3. Поток преобразований данных

```mermaid
flowchart LR
    CSV[adult.csv]
    Raw[(raw_data)]
    Clean[(clean_data)]
    Train[(in-memory<br/>X_train/y_train)]
    Test[(in-memory<br/>X_test/y_test)]
    Model[(model.joblib<br/>+ MLflow)]
    Audit[(audit_log)]

    CSV -->|extract+transform| Raw
    Raw -->|cleaning| Clean
    Clean -->|prepare_features| Train
    Clean -->|prepare_features| Test
    Train -->|fit| Model
    Test -->|evaluate| Model
    Model -->|inference| Audit
```

---

## 4. Обоснование выбора PostgreSQL

| Критерий | PostgreSQL | SQLite | MongoDB |
|---|---|---|---|
| ACID | ✅ | ✅ | ✅ (с 4.0) |
| Поддержка многопользовательской работы | ✅ | ❌ (writer lock) | ✅ |
| Сильная типизация | ✅ | ⚠️ (dynamic) | ❌ (schema-less) |
| Поддержка JOIN | ✅ | ✅ | ⚠️ ($lookup) |
| JSON-поля | ✅ (jsonb) | ⚠️ (text) | ✅ нативно |
| Индексы | ✅ B-tree, GIN, GiST | ✅ B-tree | ✅ |
| Подходит для аналитики | ✅ | ⚠️ (single-writer) | ❌ (плохо для агрегаций) |
| Production-ready | ✅ | ⚠️ (только embedded) | ✅ |
| Миграции (Alembic) | ✅ | ✅ | ⚠️ (нестандарт) |
| Лицензия | PostgreSQL License (свободная) | Public Domain | SSPL |

**Решение:** PostgreSQL.

**Аргументация:**
1. **Аналитический workload.** Запросы типа `SELECT sex, AVG(income_binary) FROM clean_data GROUP BY sex` — родная задача для реляционной СУБД с оптимизатором, для MongoDB пришлось бы городить aggregation pipeline.
2. **Типизация важна для качества данных.** При загрузке через SQLAlchemy несовпадение типов будет отловлено сразу, тогда как в MongoDB ошибочные записи протекут.
3. **JOIN между audit_log и model_results** в будущем расширении — естественно в SQL, неуклюже в NoSQL.
4. **Зрелость экосистемы.** Поддерживается всеми BI-инструментами, MLflow тоже умеет складывать tracking в Postgres при необходимости.
5. **Для проекта, демонстрирующего этику ИИ в Big Data**, выбор production-grade SUBD соответствует декларируемой серьёзности подхода.

SQLite не подходит — однопользовательская, не выдерживает параллельных запросов из FastAPI и Streamlit одновременно.
MongoDB не подходит — данные строго табличные, агрегации частые, выгод от schema-less нет.

---

## 5. Версионирование данных

Используется лёгкая схема без DVC:
- При каждом обучении модели вычисляется **SHA-256 от первых 1 000 000 байт CSV-файла**.
- Хэш логируется как `mlflow.log_param("dataset_hash", hash)`.
- Это позволяет в будущем доказать, на каких именно данных обучалась модель версии X, без хранения копий датасета.

Для production-сценариев предусмотрена миграция на DVC (Data Version Control) — описано в `docs/05_MLOps.md`.
