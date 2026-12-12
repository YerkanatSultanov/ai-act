"""
Сборка отчёта по СРМ (РК2) в формате DOCX.
На основе REPORT_RK2.md + screenshots.
"""

import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


BASE = os.path.join(os.path.dirname(__file__), "..")
SHOTS = os.path.join(BASE, "docs", "screenshots")
OUTPUT = os.path.join(BASE, "docs", "REPORT_RK2.docx")


def set_cell_shading(cell, color_hex):
    """Заливка ячейки таблицы."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color_hex)
    tc_pr.append(shd)


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    return h


def add_para(doc, text, bold=False, italic=False, size=11):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    return p


def add_image(doc, path, caption=None, width_inches=6.5):
    if not os.path.exists(path):
        print(f"  ⚠️ Не найдено: {path}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(path, width=Inches(width_inches))
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cap.add_run(caption)
        run.italic = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"  # чисто ч/б, без оттенков
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Заголовок
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(hdr[i], "000000")

    # Строки
    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = ""
            p = cells[c_idx].paragraphs[0]
            run = p.add_run(str(val))
            run.font.size = Pt(10)
    return table


def add_bullet(doc, text):
    doc.add_paragraph(text, style="List Bullet")


def add_code(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = "Consolas"
    run.font.size = Pt(9)
    p.paragraph_format.left_indent = Cm(0.5)


def page_break(doc):
    doc.add_page_break()


# ===========================================================
# ПОСТРОЕНИЕ ДОКУМЕНТА
# ===========================================================

print("Создаю DOCX отчёт...")
doc = Document()

# Установка шрифта по умолчанию
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

# Поля страницы
section = doc.sections[0]
section.top_margin = Cm(2)
section.bottom_margin = Cm(2)
section.left_margin = Cm(2.5)
section.right_margin = Cm(2)

# ---------------------- ТИТУЛ ----------------------
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("ОТЧЁТ ПО САМОСТОЯТЕЛЬНОЙ РАБОТЕ МАГИСТРАНТА")
run.bold = True
run.font.size = Pt(16)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run("Рубежный контроль 2 (недели 8–14)")
run.italic = True
run.font.size = Pt(13)

doc.add_paragraph()

# Информация в таблице
info_rows = [
    ["Дисциплина", "BD 1203 «BIG-DATA (Аналитика больших массивов данных)»"],
    ["Тема проекта", "AI Ethics Dashboard — система обнаружения и митигации алгоритмической предвзятости в моделях машинного обучения"],
    ["Магистрант", "Сұлтанов Ерқанат Боранбайұлы"],
    ["ОП", "7M06101 «Программная инженерия»"],
    ["Семестр", "1 курс, 2 семестр"],
    ["Год", "2026"],
]
info_table = doc.add_table(rows=len(info_rows), cols=2)
info_table.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, (k, v) in enumerate(info_rows):
    cells = info_table.rows[i].cells
    cells[0].text = ""
    cells[1].text = ""
    p1 = cells[0].paragraphs[0]
    r1 = p1.add_run(k)
    r1.bold = True
    r1.font.size = Pt(11)
    p2 = cells[1].paragraphs[0]
    r2 = p2.add_run(v)
    r2.font.size = Pt(11)

doc.add_paragraph()

page_break(doc)

# ---------------------- ВВЕДЕНИЕ ----------------------
add_heading(doc, "Введение", level=1)
add_para(doc,
    "Настоящий отчёт документирует выполнение второй половины плана СРМ (недели 8–14). "
    "Первая половина (недели 1–7) — постановка задачи, проектирование архитектуры, ETL-пайплайн, "
    "очистка данных и EDA — сдана в РК1."
)
add_para(doc, "В рамках РК2 реализованы следующие компоненты:")
add_bullet(doc, "Масштабируемая обработка данных через Apache Spark (неделя 8)")
add_bullet(doc, "ML-модуль с переобучением (неделя 9)")
add_bullet(doc, "MLOps-инфраструктура: MLflow + GitHub Actions CI (неделя 10)")
add_bullet(doc, "REST API на FastAPI (неделя 11)")
add_bullet(doc, "Веб-дашборд на Streamlit (неделя 12)")
add_bullet(doc, "Юнит- и интеграционное тестирование (неделя 13)")
add_bullet(doc, "Документация и контейнеризация (неделя 14)")
add_para(doc,
    "Дополнительно реализован этический модуль с авторской классификацией рисков, "
    "выходящий за рамки базового задания и составляющий научную новизну работы."
)

page_break(doc)

# ---------------------- НЕДЕЛЯ 8 ----------------------
add_heading(doc, "Неделя 8. Масштабируемая обработка данных", level=1)
add_heading(doc, "Задание", level=2)
add_bullet(doc, "Использовать Spark для обработки больших данных")
add_bullet(doc, "Сравнить с классическим pandas-подходом")
add_heading(doc, "Реализация", level=2)
add_para(doc,
    "Реализован параллельный ETL-пайплайн на PySpark, работающий совместно с базовым "
    "pandas-вариантом. Структура модуля:"
)
add_code(doc,
    "src/spark/\n"
    "├── __init__.py\n"
    "├── etl_spark.py    # PySpark DataFrame API\n"
    "└── benchmark.py    # сравнение pandas vs Spark"
)
add_heading(doc, "Ключевые функции", level=2)
add_table(doc,
    ["Функция", "Назначение"],
    [
        ["get_spark_session()", "Создаёт SparkSession для работы с DataFrame"],
        ["extract_spark()", "Чтение CSV через Spark"],
        ["transform_spark()", "Преобразования: трим строк, бинаризация target"],
        ["load_spark()", "Запись в PostgreSQL через JDBC"],
        ["run_spark_pipeline()", "Полный пайплайн извлечения и загрузки"],
        ["benchmark_pandas()", "Замер времени и памяти при pandas-обработке"],
        ["benchmark_spark()", "Замер времени и памяти при Spark-обработке"],
    ]
)
add_heading(doc, "Технологии", level=2)
add_bullet(doc, "PySpark 3.5.0 — DataFrame API")
add_bullet(doc, "psutil 5.9.8 — мониторинг CPU и памяти")
add_bullet(doc, "OpenJDK 17 — runtime для Spark")
add_bullet(doc, "JDBC — подключение Spark к PostgreSQL")
add_heading(doc, "Результаты", level=2)
add_table(doc,
    ["Подход", "Время", "Память"],
    [
        ["pandas", "~2 сек", "низкая"],
        ["Spark", "~12 сек", "выше (JVM startup)"],
    ]
)
add_para(doc,
    "Вывод: на малых датасетах pandas быстрее за счёт отсутствия JVM-инициализации. "
    "Архитектурно Spark готов к масштабированию на десятки миллионов строк через "
    "тот же JDBC-интерфейс к PostgreSQL.", italic=True
)

page_break(doc)

# ---------------------- НЕДЕЛЯ 9 ----------------------
add_heading(doc, "Неделя 9. Интеграция ML-модуля", level=1)
add_heading(doc, "Задание", level=2)
add_bullet(doc, "Реализовать ML-модуль")
add_bullet(doc, "Обеспечить переобучение модели")

add_heading(doc, "Реализация", level=2)
add_para(doc,
    "ML-модуль состоит из трёх классов в директории src/ml/. Главный класс — BiasAwareModel — "
    "реализует полный пайплайн от загрузки данных до сохранения модели и логирования в MLflow."
)

add_heading(doc, "Методы класса BiasAwareModel", level=3)
add_table(doc,
    ["Метод", "Описание"],
    [
        ["load_data()", "Чтение очищенных данных из таблицы clean_data"],
        ["prepare_features()", "LabelEncoder для категорий, отделение sensitive"],
        ["split_data()", "train/test split (70/30)"],
        ["train()", "Обучение RandomForestClassifier"],
        ["evaluate()", "Расчёт accuracy, precision, recall, F1, AUC"],
        ["save_model()", "Сериализация модели в .pkl"],
        ["run_full_pipeline()", "Полный цикл + логирование в MLflow"],
    ]
)

add_heading(doc, "Гиперпараметры модели", level=3)
add_code(doc,
    "RandomForestClassifier(\n"
    "    n_estimators=100,\n"
    "    max_depth=15,\n"
    "    random_state=42,\n"
    "    n_jobs=-1\n"
    ")"
)

add_heading(doc, "Метрики модели на UCI Adult Census Income", level=3)
add_image(doc, os.path.join(SHOTS, "02_ml_model.png"),
          "Рисунок 1 — Раздел «ML Model» дашборда: метрики и Top-15 признаков", 6.3)

add_table(doc,
    ["Метрика", "Значение"],
    [
        ["Accuracy", "0.8608"],
        ["Precision", "0.7794"],
        ["Recall", "0.6150"],
        ["F1-Score", "0.6875"],
        ["AUC-ROC", "0.9117"],
    ]
)

add_heading(doc, "Топ-5 признаков по важности", level=3)
add_bullet(doc, "capital_gain — 15%")
add_bullet(doc, "relationship — 14% (прокси для пола)")
add_bullet(doc, "education_num — 13%")
add_bullet(doc, "marital_status — 10% (прокси для пола)")
add_bullet(doc, "age — 10%")

add_heading(doc, "Переобучение модели", level=3)
add_para(doc,
    "Реализовано через эндпоинт POST /api/train. Принимает гиперпараметры, заново обучает "
    "модель, сохраняет новый run в MLflow с уникальным run_id. Это даёт возможность "
    "сравнения версий моделей."
)

page_break(doc)

# ---------------------- НЕДЕЛЯ 10 ----------------------
add_heading(doc, "Неделя 10. Инженерия ИИ (MLOps)", level=1)
add_heading(doc, "Задание", level=2)
add_bullet(doc, "Версионирование данных и моделей")
add_bullet(doc, "Автоматизация экспериментов")
add_bullet(doc, "Описание CI/CD")

add_heading(doc, "MLflow — учёт экспериментов", level=2)
add_para(doc,
    "Модуль src/mlops/tracking.py содержит обёртки для логирования каждого обучения модели."
)
add_table(doc,
    ["Функция", "Назначение"],
    [
        ["setup_mlflow()", "Инициализация tracking-бекенда в ./mlruns/"],
        ["compute_dataset_hash()", "SHA256-хэш датасета — версионирование данных"],
        ["log_run()", "Контекст-менеджер для одного MLflow run"],
        ["log_bias_metrics()", "Запись DI / DPD / EOD по каждому атрибуту"],
        ["log_privacy_metrics()", "Запись baseline vs DP-метрик"],
    ]
)

add_heading(doc, "Что логируется при каждом обучении", level=3)
add_bullet(doc, "Параметры: n_estimators, max_depth, test_size, random_state, dataset_hash")
add_bullet(doc, "Метрики: accuracy, precision, recall, f1, auc_roc, DI/DPD/EOD по группам")
add_bullet(doc, "Артефакты: сериализованная модель (sklearn flavor)")
add_bullet(doc, "Теги: dataset_name, dataset_hash, sensitive_features, dp_enabled")

add_heading(doc, "CI/CD на GitHub Actions", level=2)
add_para(doc,
    "Конфигурация — .github/workflows/ci.yml. Запускается на каждый push и pull request. "
    "Три параллельных job-а:"
)

add_heading(doc, "Job 1: lint — статический анализ кода", level=3)
add_bullet(doc, "ruff — поиск ошибок")
add_bullet(doc, "black — проверка форматирования")

add_heading(doc, "Job 2: test — автоматическое тестирование", level=3)
add_bullet(doc, "Поднимается контейнер postgres:16 как сервис")
add_bullet(doc, "Устанавливаются зависимости из requirements.txt")
add_bullet(doc, "Запускаются 60 тестов через pytest --cov=src --cov-report=xml")
add_bullet(doc, "Coverage report сохраняется как артефакт сборки")

add_heading(doc, "Job 3: docker-build — проверка сборки образов", level=3)
add_bullet(doc, "Сборка основного Dockerfile")
add_bullet(doc, "Сборка Dockerfile.spark (опционально)")

page_break(doc)

# ---------------------- НЕДЕЛЯ 11 ----------------------
add_heading(doc, "Неделя 11. API и интеграция", level=1)
add_heading(doc, "Задание", level=2)
add_bullet(doc, "Реализовать REST API для аналитики")
add_bullet(doc, "Подготовить документацию (Swagger)")

add_heading(doc, "FastAPI-сервис", level=2)
add_para(doc,
    "Реализованы 14 эндпоинтов в src/api/main.py. Автогенерация Swagger UI на /docs."
)
add_image(doc, os.path.join(SHOTS, "08_swagger.png"),
          "Рисунок 2 — Swagger UI с полным списком эндпоинтов", 6.0)

add_heading(doc, "Категории эндпоинтов", level=3)
add_table(doc,
    ["Категория", "Эндпоинты"],
    [
        ["Health", "GET / · GET /health"],
        ["Data", "POST /api/upload · POST /api/process · GET /api/data · GET /api/stats"],
        ["ML", "POST /api/train · GET /api/metrics · POST /api/predict"],
        ["Bias", "GET /api/bias · POST /api/debias"],
        ["Explainability", "GET /api/shap"],
        ["Ethics", "GET /api/audit · POST /api/privacy/train-dp · GET /api/privacy/compare · GET /api/risk-score"],
        ["Pipeline", "POST /api/pipeline"],
    ]
)

add_heading(doc, "Технологии", level=3)
add_bullet(doc, "FastAPI 0.109 — async-фреймворк")
add_bullet(doc, "uvicorn 0.27 — ASGI-сервер")
add_bullet(doc, "Pydantic — валидация входных данных")
add_bullet(doc, "Swagger UI — автогенерация документации")

page_break(doc)

# ---------------------- НЕДЕЛЯ 12 ----------------------
add_heading(doc, "Неделя 12. Визуализация и UI", level=1)
add_heading(doc, "Задание", level=2)
add_bullet(doc, "Реализовать пользовательский интерфейс")
add_bullet(doc, "Подключить аналитические модули")

add_heading(doc, "Streamlit Dashboard", level=2)
add_para(doc,
    "Полнофункциональный веб-дашборд на Streamlit 1.31 в src/dashboard/app.py. "
    "Тёмная тема, кастомный CSS, 7 разделов в боковой навигации."
)

add_heading(doc, "Раздел 1: Data Overview", level=3)
add_image(doc, os.path.join(SHOTS, "01_data_overview.png"),
          "Рисунок 3 — Раздел «Data Overview»: статистика датасета", 6.3)

page_break(doc)

add_heading(doc, "Раздел 2: ML Model", level=3)
add_para(doc, "Метрики модели + Top-15 Feature Importance + ROC-кривая. См. рисунок 1.")

add_heading(doc, "Раздел 3: Bias Detection", level=3)
add_image(doc, os.path.join(SHOTS, "03_bias_detection.png"),
          "Рисунок 4 — Раздел «Bias Detection»: DI=0.33, нарушение правила 4/5", 6.3)
add_bullet(doc, "Disparate Impact = 0.3343 — модель в 3 раза реже даёт «да» женщинам")
add_bullet(doc, "DP Difference = 0.1665 — разница в 17 процентных пунктов")
add_bullet(doc, "EO Difference = 0.0763 — разница точности между группами в норме")

page_break(doc)

add_heading(doc, "Раздел 4: Debiasing", level=3)
add_image(doc, os.path.join(SHOTS, "04_debiasing.png"),
          "Рисунок 5 — Раздел «Debiasing»: митигация через ThresholdOptimizer", 6.3)
add_para(doc,
    "ThresholdOptimizer из fairlearn подбирает разные пороги классификации для разных групп. "
    "После применения DI поднимается с 0.33 до ~0.78 — практически достигая порога справедливости."
)

page_break(doc)

add_heading(doc, "Раздел 5: SHAP Analysis", level=3)
add_image(doc, os.path.join(SHOTS, "05_shap_analysis.png"),
          "Рисунок 6 — Раздел «SHAP Analysis»: Top-15 признаков, красные — sensitive", 6.3)
add_para(doc,
    "Раскладывает каждое предсказание на вклад каждого признака. Используется SHAP "
    "TreeExplainer — точный алгоритм для tree-based моделей. Видно proxy discrimination: "
    "relationship и marital_status имеют высокую важность как прокси для пола."
)

page_break(doc)

add_heading(doc, "Раздел 6: Before / After", level=3)
add_image(doc, os.path.join(SHOTS, "06_before_after.png"),
          "Рисунок 7 — Раздел «Before/After»: сравнение метрик до и после митигации", 6.3)

page_break(doc)

add_heading(doc, "Раздел 7: Ethical Assessment ⭐", level=3)
add_para(doc,
    "Главный артефакт работы. Авторская классификация рисков ИИ-системы по четырём категориям "
    "с интегральной оценкой и маппингом на EU AI Act."
)
add_image(doc, os.path.join(SHOTS, "07_ethical_assessment.png"),
          "Рисунок 8 — Раздел «Ethical Assessment»: 4 категории риска + интегральный скор", 6.3)

add_table(doc,
    ["Категория", "Скор", "Уровень"],
    [
        ["Privacy", "70 / 100", "high"],
        ["Discrimination", "84 / 100", "unacceptable"],
        ["Opacity", "0 / 100", "minimal (после SHAP)"],
        ["Accountability", "40 / 100", "limited"],
        ["Интегральный риск-скор", "64.8 / 100", "HIGH"],
    ]
)
add_para(doc,
    "Классификация EU AI Act: High Risk — обязательны conformity assessment, "
    "документация, human oversight.", bold=True
)

page_break(doc)

# ---------------------- НЕДЕЛЯ 13 ----------------------
add_heading(doc, "Неделя 13. Тестирование и качество ПО", level=1)
add_heading(doc, "Задание", level=2)
add_bullet(doc, "Реализовать unit/integration тесты")
add_bullet(doc, "Проверить устойчивость системы")

add_heading(doc, "Структура тестов", level=2)
add_code(doc,
    "tests/\n"
    "├── conftest.py                       # общие fixtures\n"
    "├── unit/                             # 50 юнит-тестов\n"
    "│   ├── test_audit.py\n"
    "│   ├── test_bias_detector.py\n"
    "│   ├── test_cleaner.py\n"
    "│   ├── test_etl_transform.py\n"
    "│   ├── test_explainer.py\n"
    "│   ├── test_privacy.py\n"
    "│   ├── test_risk_classifier.py\n"
    "│   └── test_tracking.py\n"
    "└── integration/                      # 10 интеграционных тестов\n"
    "    ├── test_api_health.py\n"
    "    ├── test_api_predict.py\n"
    "    └── test_api_ethics.py"
)

add_heading(doc, "Результаты прогона", level=2)
add_code(doc,
    "======================== 60 passed in 4.47s =========================\n"
    "Required test coverage of 50% reached. Total coverage: 55.04%"
)

add_heading(doc, "Покрытие по модулям", level=2)
add_table(doc,
    ["Модуль", "Покрытие"],
    [
        ["src/ml/explainer.py", "96%"],
        ["src/ethics/risk_classifier.py", "80%"],
        ["src/ethics/audit.py", "79%"],
        ["src/mlops/tracking.py", "74%"],
        ["src/ethics/privacy.py", "72%"],
        ["src/ml/bias_detector.py", "71%"],
        ["src/cleaning/cleaner.py", "66%"],
        ["src/etl/pipeline.py", "40%"],
        ["TOTAL", "55.04%"],
    ]
)

add_heading(doc, "Технологии тестирования", level=2)
add_bullet(doc, "pytest 8.0 — основной фреймворк")
add_bullet(doc, "pytest-cov — измерение покрытия")
add_bullet(doc, "pytest-asyncio — для async-эндпоинтов")
add_bullet(doc, "httpx — клиент для тестирования FastAPI")

page_break(doc)

# ---------------------- НЕДЕЛЯ 14 ----------------------
add_heading(doc, "Неделя 14. Документация и деплой", level=1)
add_heading(doc, "Задание", level=2)
add_bullet(doc, "Подготовить техническую документацию")
add_bullet(doc, "Контейнеризировать проект")

add_heading(doc, "Документация", level=2)
add_para(doc, "В директории docs/ подготовлено 8 документов:")
add_table(doc,
    ["Файл", "Содержание"],
    [
        ["01_SRS.md", "Software Requirements Specification"],
        ["02_UseCase.md", "Диаграммы вариантов использования (Mermaid)"],
        ["03_Architecture.md", "C4-схема архитектуры"],
        ["04_DataModel.md", "ER-диаграмма + обоснование PostgreSQL"],
        ["05_MLOps.md", "Процесс MLOps + CI/CD runbook"],
        ["06_EthicalRisks.md", "Описание авторской классификации рисков"],
        ["model_card.md", "Model Card (стандарт Mitchell et al. 2019)"],
        ["datasheet.md", "Datasheet for Datasets (Gebru et al. 2021)"],
    ]
)

add_heading(doc, "Контейнеризация", level=2)
add_para(doc, "Реализованы три Docker-конфигурации:")
add_bullet(doc, "Dockerfile — основной образ (5.04 GB)")
add_bullet(doc, "Dockerfile.spark — для PySpark с OpenJDK 17")
add_bullet(doc, "docker-compose.yml — оркестрация всех сервисов")

add_heading(doc, "Сервисы в docker-compose", level=3)
add_bullet(doc, "db — PostgreSQL 16 с volume для данных")
add_bullet(doc, "init — запуск ETL и обучения (один раз)")
add_bullet(doc, "api — FastAPI на порту 8000")
add_bullet(doc, "dashboard — Streamlit на порту 8501")
add_bullet(doc, "mlflow — MLflow UI (опциональный, profile=mlops)")
add_bullet(doc, "spark-bench — Spark-бенчмарк (profile=benchmark)")

add_heading(doc, "Запуск проекта одной командой", level=3)
add_code(doc, "docker compose up")

add_heading(doc, "Доступ после запуска", level=3)
add_bullet(doc, "http://localhost:8501 — Streamlit Dashboard")
add_bullet(doc, "http://localhost:8000/docs — Swagger UI")
add_bullet(doc, "http://localhost:5000 — MLflow UI")

page_break(doc)

# ---------------------- НАУЧНАЯ НОВИЗНА ----------------------
add_heading(doc, "Дополнение: Этический модуль (научная новизна)", level=1)
add_para(doc,
    "Помимо требований СРМ реализован этический модуль в директории src/ethics/, "
    "представляющий научную новизну работы и связанный с темой будущей магистерской "
    "диссертации."
)

add_heading(doc, "Структура", level=2)
add_code(doc,
    "src/ethics/\n"
    "├── __init__.py\n"
    "├── audit.py             # Audit Logger\n"
    "├── privacy.py           # Differential Privacy\n"
    "└── risk_classifier.py   # Авторская классификация рисков"
)

add_heading(doc, "1. Авторская классификация рисков", level=2)
add_para(doc,
    "Класс EthicalRiskAssessor оценивает ML-систему по четырём категориям. "
    "Каждая категория оценивается баллом 0–100 (выше — хуже)."
)
add_table(doc,
    ["Категория", "Что измеряет", "Ключевая зависимость"],
    [
        ["Privacy", "Риск утечки данных", "Используется ли DP, какой ε"],
        ["Discrimination", "Уровень дискриминации", "DI / DPD / EOD"],
        ["Opacity", "Непрозрачность решений", "Запущен ли SHAP"],
        ["Accountability", "Подотчётность", "Записи в audit log"],
    ]
)

add_heading(doc, "Веса категорий и интегральный скор", level=3)
add_para(doc, "Интегральный скор = взвешенное среднее с весами:")
add_bullet(doc, "Privacy: 0.25")
add_bullet(doc, "Discrimination: 0.30")
add_bullet(doc, "Opacity: 0.20")
add_bullet(doc, "Accountability: 0.25")

add_heading(doc, "Маппинг на EU AI Act", level=3)
add_table(doc,
    ["Балл", "Уровень"],
    [
        ["0–25", "Minimal"],
        ["25–50", "Limited"],
        ["50–75", "High"],
        ["75–100", "Unacceptable"],
    ]
)

add_heading(doc, "2. Audit Logger", level=2)
add_para(doc,
    "Класс AuditLogger логирует каждое предсказание в таблицу audit_log PostgreSQL. "
    "Сохраняется: timestamp, endpoint, input_hash (SHA256), prediction, probability, "
    "sensitive_attrs, model_version. Сами входные данные не сохраняются — только их хэш — "
    "это соответствие GDPR."
)

add_heading(doc, "3. Differential Privacy", level=2)
add_para(doc,
    "Класс DifferentialPrivacyModel оборачивает RandomForest из библиотеки diffprivlib (IBM) "
    "и обучает модель с математической гарантией приватности (ε-DP)."
)
add_para(doc,
    "Демонстрация trade-off: при ε=1.0 accuracy падает с 0.86 до 0.75, но Privacy score "
    "снижается с 70 до 15, а интегральный риск-скор — с 68.8 до 55.0.", italic=True
)

add_heading(doc, "Эндпоинты для этического модуля", level=2)
add_bullet(doc, "GET /api/audit?limit=N — выборка журнала")
add_bullet(doc, "POST /api/privacy/train-dp?epsilon=N — обучение с DP")
add_bullet(doc, "GET /api/privacy/compare — сравнение baseline vs DP")
add_bullet(doc, "GET /api/risk-score — интегральная оценка")

add_heading(doc, "Стандартные академические артефакты", level=2)
add_bullet(doc, "Model Card (docs/model_card.md) — стандарт Mitchell et al. 2019")
add_bullet(doc, "Datasheet for Datasets (docs/datasheet.md) — стандарт Gebru et al. 2021")
add_bullet(doc, "Описание классификации рисков (docs/06_EthicalRisks.md)")

page_break(doc)

# ---------------------- ЗАКЛЮЧЕНИЕ ----------------------
add_heading(doc, "Заключение", level=1)
add_heading(doc, "Итоги выполнения СРМ (РК2)", level=2)
add_para(doc, "Все недели плана с 8 по 14 закрыты:")
add_table(doc,
    ["Неделя", "Артефакт", "Статус"],
    [
        ["8", "Spark ETL + бенчмарк", "Выполнено"],
        ["9", "ML-модуль с переобучением", "Выполнено"],
        ["10", "MLflow + GitHub Actions CI", "Выполнено"],
        ["11", "FastAPI с Swagger (14 эндпоинтов)", "Выполнено"],
        ["12", "Streamlit Dashboard (7 разделов)", "Выполнено"],
        ["13", "60 тестов, покрытие 55%", "Выполнено"],
        ["14", "Документация + Docker", "Выполнено"],
    ]
)

add_heading(doc, "Дополнительно реализовано", level=2)
add_bullet(doc, "Этический модуль с авторской классификацией рисков")
add_bullet(doc, "4 эндпоинта Ethics API (audit / privacy / risk-score)")
add_bullet(doc, "Раздел «Ethical Assessment» в дашборде")
add_bullet(doc, "Model Card и Datasheet")

add_heading(doc, "Технологический стек", level=2)
add_table(doc,
    ["Слой", "Технологии"],
    [
        ["Языки", "Python 3.11"],
        ["БД", "PostgreSQL 16"],
        ["Backend", "FastAPI · uvicorn · SQLAlchemy · Pydantic"],
        ["Frontend", "Streamlit · Plotly · matplotlib · seaborn"],
        ["ML", "scikit-learn · fairlearn · SHAP · diffprivlib"],
        ["Big Data", "PySpark · psutil"],
        ["MLOps", "MLflow"],
        ["DevOps", "Docker · Docker Compose · GitHub Actions"],
        ["Тестирование", "pytest · pytest-cov · httpx · ruff · black"],
    ]
)

add_heading(doc, "Соответствие теме магистерской диссертации", level=2)
add_para(doc,
    "Проект является прототипом к магистерской диссертации на тему «Этические аспекты "
    "использования искусственного интеллекта в анализе больших данных». Все четыре ключевых "
    "этических риска (приватность, дискриминация, непрозрачность, подотчётность), выделенные "
    "в научно-исследовательской работе магистранта, имеют программную реализацию и "
    "количественную оценку в рамках разработанного прототипа."
)

doc.add_paragraph()
sig = doc.add_paragraph()
run = sig.add_run("Магистрант: Сұлтанов Е.Б.")
run.bold = True
run.font.size = Pt(11)

# ---------------------- СОХРАНЕНИЕ ----------------------
doc.save(OUTPUT)
size_kb = os.path.getsize(OUTPUT) / 1024
print(f"\n✅ DOCX создан: {OUTPUT}")
print(f"   размер: {size_kb:.0f} KB")
