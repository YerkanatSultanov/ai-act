"""
Бенчмарк pandas vs Spark — сравнение классического и Big Data подходов
к обработке данных.

Дублирует UCI Adult несколько раз, чтобы получить разные размеры данных,
и измеряет время и пиковую память для extract+transform на каждой технологии.
Результат сохраняется в logs/benchmarks/benchmark_<ts>.json.
"""

import json
import logging
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from configs.config import BENCHMARK_DIR, COLUMN_NAMES, RAW_CSV

logger = logging.getLogger(__name__)


def _peak_memory_mb() -> float:
    """Текущая RSS в МБ через psutil."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return -1.0


def _replicate_csv(src_csv: str, dst_csv: str, multiplier: int) -> int:
    """Создаёт CSV размером ~multiplier раз больше исходного."""
    import pandas as pd

    df = pd.read_csv(src_csv, names=COLUMN_NAMES, sep=r",\s*", engine="python", na_values=["?"])
    big = pd.concat([df] * multiplier, ignore_index=True)
    big.to_csv(dst_csv, index=False, header=False)
    return len(big)


def benchmark_pandas(csv_path: str) -> dict:
    """Замер extract+transform через pandas."""
    import pandas as pd

    from src.etl.pipeline import transform

    mem_before = _peak_memory_mb()
    t0 = time.perf_counter()

    df = pd.read_csv(
        csv_path,
        names=COLUMN_NAMES,
        sep=r",\s*",
        engine="python",
        na_values=["?", " ?", "? ", " ? "],
        skipinitialspace=True,
    )
    df = df.dropna(how="all")
    df = transform(df)

    elapsed = time.perf_counter() - t0
    mem_after = _peak_memory_mb()

    return {
        "engine": "pandas",
        "rows_processed": len(df),
        "elapsed_seconds": round(elapsed, 3),
        "peak_memory_mb": round(mem_after, 1),
        "memory_delta_mb": round(mem_after - mem_before, 1),
    }


def benchmark_spark(csv_path: str) -> dict:
    """Замер extract+transform через PySpark."""
    from src.spark.etl_spark import extract_spark, get_spark_session, transform_spark

    mem_before = _peak_memory_mb()
    t0 = time.perf_counter()

    spark = get_spark_session(app_name="benchmark")
    try:
        df = extract_spark(spark, csv_path)
        df = transform_spark(df)
        rows = df.count()
    finally:
        spark.stop()

    elapsed = time.perf_counter() - t0
    mem_after = _peak_memory_mb()

    return {
        "engine": "spark",
        "rows_processed": rows,
        "elapsed_seconds": round(elapsed, 3),
        "peak_memory_mb": round(mem_after, 1),
        "memory_delta_mb": round(mem_after - mem_before, 1),
    }


def run_benchmark(multipliers=(1, 5, 20)) -> dict:
    """
    Сравнивает pandas vs Spark на разных размерах входа.
    multipliers — во сколько раз дублировать UCI Adult (32k строк × N).
    """
    os.makedirs(BENCHMARK_DIR, exist_ok=True)
    results = {
        "started_at": datetime.now().isoformat(),
        "source_csv": RAW_CSV,
        "runs": [],
    }

    for m in multipliers:
        if m == 1:
            test_csv = RAW_CSV
            n_rows = None
        else:
            test_csv = os.path.join(BENCHMARK_DIR, f"adult_x{m}.csv")
            if not os.path.exists(test_csv):
                logger.info(f"Создаём тестовый файл x{m}: {test_csv}")
                n_rows = _replicate_csv(RAW_CSV, test_csv, m)
            else:
                n_rows = None

        logger.info(f"=== Multiplier x{m} ===")

        try:
            r_pandas = benchmark_pandas(test_csv)
        except Exception as e:
            logger.warning(f"pandas failed: {e}")
            r_pandas = {"engine": "pandas", "error": str(e)}

        try:
            r_spark = benchmark_spark(test_csv)
        except Exception as e:
            logger.warning(f"spark failed: {e}")
            r_spark = {"engine": "spark", "error": str(e)}

        results["runs"].append({"multiplier": m, "pandas": r_pandas, "spark": r_spark})
        logger.info(f"pandas: {r_pandas}")
        logger.info(f"spark:  {r_spark}")

    out_path = os.path.join(
        BENCHMARK_DIR, f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"\nРезультаты: {out_path}")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    res = run_benchmark()
    print("\n=== СВОДКА ===")
    for run in res["runs"]:
        m = run["multiplier"]
        p = run["pandas"].get("elapsed_seconds", "ERR")
        s = run["spark"].get("elapsed_seconds", "ERR")
        print(f"  x{m}: pandas={p}s, spark={s}s")
