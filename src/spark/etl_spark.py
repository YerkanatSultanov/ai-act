"""
Альтернативный ETL на PySpark — масштабируемая обработка данных.

Использование:
    from src.spark.etl_spark import run_spark_pipeline
    run_spark_pipeline()

Внимание: для запуска нужен установленный JDK 17+ (см. Dockerfile.spark).
JDBC-драйвер Postgres подгружается через --packages при создании SparkSession.
"""

import logging
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from configs.config import (
    COLUMN_NAMES,
    DB_CONFIG,
    RAW_CSV,
    TABLE_RAW,
)

logger = logging.getLogger(__name__)


def get_spark_session(app_name: str = "ai_ethics_etl"):
    """
    Создаёт SparkSession с подгруженным Postgres JDBC-драйвером.
    """
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.jars.packages", "org.postgresql:postgresql:42.7.2")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def extract_spark(spark, csv_path: str = RAW_CSV):
    """Прочитать CSV с UCI Adult в Spark DataFrame."""
    from pyspark.sql.functions import col, trim

    logger.info(f"[Spark] EXTRACT из {csv_path}")
    start = datetime.now()

    # UCI Adult CSV без заголовка, поля разделены ", "
    df = (
        spark.read.option("header", "false")
        .option("inferSchema", "true")
        .option("sep", ",")
        .option("nullValue", "?")
        .csv(csv_path)
    )

    # Назначаем имена колонок
    for i, name in enumerate(COLUMN_NAMES):
        df = df.withColumnRenamed(f"_c{i}", name)

    # Триммим строковые поля
    for c in df.columns:
        if dict(df.dtypes)[c] == "string":
            df = df.withColumn(c, trim(col(c)))

    elapsed = (datetime.now() - start).total_seconds()
    logger.info(f"[Spark] EXTRACT завершён за {elapsed:.2f}с, строк: {df.count()}")
    return df


def transform_spark(df):
    """Бинаризация income / sex, очистка точки в income."""
    from pyspark.sql.functions import col, regexp_replace, when

    logger.info("[Spark] TRANSFORM")
    start = datetime.now()

    out = df.withColumn("income", regexp_replace(col("income"), r"\.", ""))
    out = out.withColumn("income_binary", when(col("income") == ">50K", 1).otherwise(0))
    out = out.withColumn("sex_binary", when(col("sex") == "Male", 1).otherwise(0))

    elapsed = (datetime.now() - start).total_seconds()
    logger.info(f"[Spark] TRANSFORM завершён за {elapsed:.2f}с")
    return out


def load_spark(df, table_name: str = TABLE_RAW + "_spark"):
    """
    Записать Spark DataFrame в Postgres через JDBC.
    Имя таблицы дополнено суффиксом _spark, чтобы не конфликтовать с pandas-пайплайном.
    """
    logger.info(f"[Spark] LOAD в '{table_name}'")
    start = datetime.now()

    jdbc_url = (
        f"jdbc:postgresql://{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    )
    properties = {
        "user": DB_CONFIG["user"],
        "password": DB_CONFIG["password"],
        "driver": "org.postgresql.Driver",
    }
    df.write.jdbc(url=jdbc_url, table=table_name, mode="overwrite", properties=properties)

    elapsed = (datetime.now() - start).total_seconds()
    logger.info(f"[Spark] LOAD завершён за {elapsed:.2f}с")


def run_spark_pipeline(csv_path: str = RAW_CSV, write_to_db: bool = True):
    """End-to-end Spark-пайплайн."""
    spark = get_spark_session()
    try:
        df = extract_spark(spark, csv_path)
        df = transform_spark(df)
        if write_to_db:
            load_spark(df)
        return df.count()
    finally:
        spark.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    count = run_spark_pipeline(write_to_db=False)
    print(f"\n[Spark] Обработано строк: {count}")
