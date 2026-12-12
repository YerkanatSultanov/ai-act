FROM python:3.11-slim

WORKDIR /app

# Системные зависимости: gcc для компиляции, libpq для psycopg2,
# git для pip-пакетов с git-зависимостями, default-jre для PySpark.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    git \
    curl \
    default-jre-headless \
    && rm -rf /var/lib/apt/lists/*

# Обновляем сборочные инструменты ДО установки тяжёлых пакетов —
# старый pip/setuptools — частая причина "exit code 2" на shap/numpy.
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

COPY requirements.txt .

# Устанавливаем зависимости тремя порциями:
# 1) лёгкие пакеты — быстро
# 2) тяжёлые научные — отдельно с увеличенным таймаутом и preferring binary
# 3) MLflow + pyspark — самые крупные
ENV PIP_DEFAULT_TIMEOUT=300 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install --prefer-binary --only-binary=:all: \
    numpy==1.26.3 \
    pandas==2.2.0 \
    scipy==1.12.0 \
 || pip install \
    numpy==1.26.3 \
    pandas==2.2.0 \
    scipy==1.12.0

RUN pip install --prefer-binary -r requirements.txt

COPY . .

EXPOSE 8000 8501

# Команда переопределяется в docker-compose.yml для каждого сервиса (init/api/dashboard)
CMD ["sh", "-c", "python run_all.py && streamlit run src/dashboard/app.py --server.address=0.0.0.0 --server.port=8501"]
