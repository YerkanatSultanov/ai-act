import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

RAW_CSV = os.path.join(DATA_RAW_DIR, "adult.csv")

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "database": os.getenv("DB_NAME", "ai_ethics"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", ""),
}

DB_URL = f"postgresql://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"

TABLE_RAW = "raw_data"
TABLE_CLEAN = "clean_data"
TABLE_MODEL_RESULTS = "model_results"
TABLE_BIAS_METRICS = "bias_metrics"
TABLE_AUDIT_LOG = "audit_log"

# MLOps
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"file://{os.path.join(BASE_DIR, 'mlruns')}")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "ai_ethics_dashboard")

# Privacy (Differential Privacy)
DP_EPSILON_DEFAULT = float(os.getenv("DP_EPSILON_DEFAULT", "1.0"))

# Benchmarks
BENCHMARK_DIR = os.path.join(BASE_DIR, "logs", "benchmarks")
os.makedirs(BENCHMARK_DIR, exist_ok=True)

DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

COLUMN_NAMES = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
]

SENSITIVE_FEATURES = ["sex", "race"]

TARGET = "income"

TEST_SIZE = 0.3
RANDOM_STATE = 42
