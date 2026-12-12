import logging
import sys
import os
import pandas as pd
from sqlalchemy import create_engine, text
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from configs.config import (
    RAW_CSV, DB_URL, TABLE_RAW, TABLE_CLEAN,
    COLUMN_NAMES, DATASET_URL, DB_CONFIG
)

LOG_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'logs')
os.makedirs(LOG_DIR, exist_ok=True)

_log_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOG_DIR, f'pipeline_{_log_timestamp}.log')),
        logging.FileHandler(os.path.join(LOG_DIR, 'latest.log'), mode='w'),
    ]
)
logger = logging.getLogger(__name__)


def create_database():
    from sqlalchemy import create_engine
    base_url = f"postgresql://{DB_CONFIG['user']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/postgres"
    engine = create_engine(base_url, isolation_level="AUTOCOMMIT")
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = 'ai_ethics'"))
        if not result.fetchone():
            conn.execute(text("CREATE DATABASE ai_ethics"))
            logger.info("База данных 'ai_ethics' создана")
        else:
            logger.info("База данных 'ai_ethics' уже существует")
    engine.dispose()

    # Миграция: создаём таблицу audit_log (для подотчётности)
    try:
        from src.ethics.audit import AuditLogger
        AuditLogger().ensure_table()
    except Exception as e:
        logger.warning(f"Не удалось создать audit_log: {e}")


def extract(filepath: str = RAW_CSV) -> pd.DataFrame:
    logger.info(f"EXTRACT: Чтение данных из {filepath}")
    start = datetime.now()

    df = pd.read_csv(
        filepath,
        names=COLUMN_NAMES,
        sep=r',\s*',
        engine='python',
        na_values=['?', ' ?', '? ', ' ? '],
        skipinitialspace=True
    )

    df = df.dropna(how='all')

    elapsed = (datetime.now() - start).total_seconds()
    logger.info(f"EXTRACT завершён: {len(df)} записей, {len(df.columns)} столбцов за {elapsed:.2f}с")
    logger.info(f"  Столбцы: {list(df.columns)}")
    logger.info(f"  Типы:\n{df.dtypes.to_string()}")

    return df


def transform(df: pd.DataFrame) -> pd.DataFrame:
    logger.info(f"TRANSFORM: Начало трансформации ({len(df)} записей)")
    start = datetime.now()

    df_clean = df.copy()

    for col in df_clean.select_dtypes(include='object').columns:
        df_clean[col] = df_clean[col].str.strip()

    if 'income' in df_clean.columns:
        df_clean['income'] = df_clean['income'].str.replace('.', '', regex=False)

    df_clean['income_binary'] = (df_clean['income'] == '>50K').astype(int)

    df_clean['sex_binary'] = (df_clean['sex'] == 'Male').astype(int)

    elapsed = (datetime.now() - start).total_seconds()
    logger.info(f"TRANSFORM завершён за {elapsed:.2f}с")
    logger.info(f"  Уникальные значения income: {df_clean['income'].unique()}")
    logger.info(f"  Распределение income:\n{df_clean['income'].value_counts().to_string()}")

    return df_clean


def load(df: pd.DataFrame, table_name: str = TABLE_RAW, db_url: str = DB_URL):
    logger.info(f"LOAD: Загрузка {len(df)} записей в таблицу '{table_name}'")
    start = datetime.now()

    engine = create_engine(db_url)

    df.to_sql(
        table_name,
        engine,
        if_exists='replace',
        index=False,
        method='multi',
        chunksize=1000
    )

    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
        count = result.scalar()

    elapsed = (datetime.now() - start).total_seconds()
    logger.info(f"LOAD завершён: {count} записей в таблице '{table_name}' за {elapsed:.2f}с")

    engine.dispose()
    return count


def run_pipeline():
    logger.info("=" * 60)
    logger.info("ЗАПУСК ETL PIPELINE")
    logger.info("=" * 60)
    start = datetime.now()

    create_database()

    df_raw = extract()

    df_transformed = transform(df_raw)

    count = load(df_transformed, TABLE_RAW)

    elapsed = (datetime.now() - start).total_seconds()
    logger.info("=" * 60)
    logger.info(f"ETL PIPELINE ЗАВЕРШЁН УСПЕШНО")
    logger.info(f"  Записей загружено: {count}")
    logger.info(f"  Общее время: {elapsed:.2f}с")
    logger.info("=" * 60)

    return df_transformed


if __name__ == "__main__":
    run_pipeline()
