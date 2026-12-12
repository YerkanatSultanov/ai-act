# MLOps — версионирование, трекинг, CI/CD

**Документ к проекту:** AI Ethics Dashboard
**Назначение:** описание подсистемы MLOps — версионирование данных и моделей, автоматизация экспериментов, CI/CD.

---

## 1. Стек

| Слой | Инструмент |
|---|---|
| Tracking | **MLflow** 2.10 (file backend) |
| Data versioning | sha256 от первого МБ CSV → MLflow `param("dataset_hash")` |
| Model registry | `mlflow.sklearn.log_model` |
| CI/CD | GitHub Actions ([.github/workflows/ci.yml](../.github/workflows/ci.yml)) |
| Lint / format | ruff 0.2 + black 24 |
| Tests | pytest 8 + httpx + pytest-cov, fail-under=60% |

DVC намеренно не используется для упрощения: проект не git-репозиторий по умолчанию, и хэширование CSV в MLflow закрывает требование версионирования данных.

---

## 2. Версионирование данных

Реализация: [src/mlops/tracking.py](../src/mlops/tracking.py), функция `compute_dataset_hash`.

```python
hash = compute_dataset_hash("data/raw/adult.csv")  # sha256 первых 1 МБ
mlflow.log_param("dataset_hash", hash)
```

Это даёт:
1. Уникальный 16-символьный идентификатор для каждой версии датасета.
2. Воспроизводимость: по run_id → находим dataset_hash → знаем, на каких данных обучалась модель.
3. Не требует git/DVC — работает в любом окружении.

**Ограничение:** хэшируется только первый МБ. Для больших файлов нужно либо хэшировать целиком, либо переходить на DVC.

---

## 3. Версионирование моделей

В коде [src/ml/model.py](../src/ml/model.py) метод `run_full_pipeline()` на каждом обучении выполняет:

```python
with log_run(run_name="rf_train", tags={...}) as run:
    mlflow.log_params({...})       # гиперпараметры + dataset_hash
    mlflow.log_metrics({...})      # accuracy, precision, recall, F1, AUC
    mlflow.log_artifact(model_path, "model_artifacts")
    mlflow.sklearn.log_model(self.model, "sklearn_model")
```

Каждый run получает уникальный `run_id`. Модель экспортируется и в `joblib`-формате (для inference в API), и через `mlflow.sklearn` (для registry). `model_version` = первые 8 символов run_id используется как тэг в audit_log.

---

## 4. Логирование bias и privacy метрик

Помимо стандартных метрик качества, в каждый run логируются:

- per-group метрики bias через `log_bias_metrics(bias_report)`:
  - `bias_sex_disparate_impact`, `bias_sex_demographic_parity_difference`, …
  - `bias_race_disparate_impact`, …
- privacy метрики через `log_privacy_metrics(comparison)` (для DP-runs):
  - `baseline_accuracy`, `dp_accuracy`, `delta_accuracy_drop`, …

Это позволяет в MLflow UI строить графики «как менялся DI от run к run» — критично для аудита fairness.

---

## 5. Запуск MLflow UI

### Локально
```bash
mlflow ui --port 5000
```

### Через docker-compose
```bash
docker compose --profile mlops up -d mlflow
# открыть http://localhost:5000
```

---

## 6. CI/CD

[.github/workflows/ci.yml](../.github/workflows/ci.yml) — три параллельных job-а:

### 6.1 lint
Запускает `ruff check` и `black --check` на `src/` и `tests/`. Failures выводятся как github-аннотации, но не блокируют merge (мягкий режим до стабилизации стиля).

### 6.2 test
Поднимает `postgres:16` как сервис, ставит зависимости, запускает `pytest` с обязательным coverage ≥ 60%. Coverage report выгружается как артефакт.

### 6.3 docker-build
Собирает основной `Dockerfile` и опционально `Dockerfile.spark`. Не пушит образы — это smoke-проверка.

---

## 7. Runbook ретренинга

```bash
# 1. Загрузить новый CSV
curl -X POST http://localhost:8000/api/upload -F "file=@new_data.csv"

# 2. Очистить
curl -X POST http://localhost:8000/api/process

# 3. Обучить (автоматически создаст MLflow run)
curl -X POST http://localhost:8000/api/train

# 4. Получить bias-отчёт
curl http://localhost:8000/api/bias

# 5. Если DI < 0.8 → митигация
curl -X POST "http://localhost:8000/api/debias?feature=sex"

# 6. Посмотреть risk-score
curl http://localhost:8000/api/risk-score

# 7. Проверить run в MLflow UI
open http://localhost:5000
```

---

## 8. Что НЕ автоматизировано (намеренно)

- **Auto-deploy в registry:** model registry в MLflow есть, но переключение «Production / Staging» делается вручную через UI. Это правильное поведение для high-stake систем — должен быть human-in-the-loop.
- **Drift detection:** не входит в текущий скоуп. Запланировано в дальнейшем развитии проекта.
- **A/B-тесты моделей:** требуют production-traffic, неприменимо к учебному прототипу.

---

## 9. Итоги

MLOps-блок в проекте — практическая иллюстрация принципа **transparency + accountability** из FAccT:
- Tracking гарантирует **воспроизводимость** экспериментов (transparency).
- Audit log + dataset hash + model version → **полный след решения** (accountability).
- CI/CD → **уверенность в качестве** изменений до развёртывания.

Эти три компоненты составляют минимально необходимый MLOps-стек для организаций, разрабатывающих этичные ИИ-системы.
