import logging
import sys
import os
import pandas as pd
from sqlalchemy import create_engine, text
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from configs.config import DB_URL, TABLE_RAW, TABLE_CLEAN

LOG_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'logs')
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
)
logger = logging.getLogger(__name__)


class DataCleaner:

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.report = {
            "initial_rows": len(df),
            "initial_cols": len(df.columns),
            "issues_found": [],
            "actions_taken": [],
        }

    def check_missing_values(self) -> dict:
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df) * 100).round(2)
        missing_info = missing[missing > 0]

        if len(missing_info) > 0:
            self.report["issues_found"].append(
                f"Пропущенные значения: {dict(missing_info)}"
            )
        return {"counts": dict(missing_info), "percentages": dict(missing_pct[missing_pct > 0])}

    def remove_duplicates(self) -> int:
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        removed = before - len(self.df)

        if removed > 0:
            self.report["actions_taken"].append(f"Удалено дубликатов: {removed}")
        logger.info(f"Дубликаты: найдено {removed}, удалено")
        return removed

    def handle_missing_values(self, strategy: str = "drop") -> int:
        before = len(self.df)

        if strategy == "drop":
            self.df = self.df.dropna()
        elif strategy == "mode":
            for col in self.df.columns:
                if self.df[col].isnull().any():
                    mode_val = self.df[col].mode()[0]
                    self.df[col] = self.df[col].fillna(mode_val)

        handled = before - len(self.df)
        self.report["actions_taken"].append(
            f"Пропуски обработаны (стратегия: {strategy}): затронуто {handled} строк"
        )
        logger.info(f"Пропуски: стратегия '{strategy}', затронуто {handled} строк")
        return handled

    def validate_ranges(self) -> list:
        errors = []

        if 'age' in self.df.columns:
            invalid_age = self.df[(self.df['age'] < 0) | (self.df['age'] > 120)]
            if len(invalid_age) > 0:
                errors.append(f"Невалидный возраст: {len(invalid_age)} записей")
                self.df = self.df[(self.df['age'] >= 0) & (self.df['age'] <= 120)]

        if 'hours_per_week' in self.df.columns:
            invalid_hours = self.df[(self.df['hours_per_week'] < 0) | (self.df['hours_per_week'] > 168)]
            if len(invalid_hours) > 0:
                errors.append(f"Невалидные часы: {len(invalid_hours)} записей")
                self.df = self.df[(self.df['hours_per_week'] >= 0) & (self.df['hours_per_week'] <= 168)]

        for col in ['capital_gain', 'capital_loss']:
            if col in self.df.columns:
                invalid = self.df[self.df[col] < 0]
                if len(invalid) > 0:
                    errors.append(f"Отрицательный {col}: {len(invalid)} записей")
                    self.df = self.df[self.df[col] >= 0]

        if errors:
            self.report["issues_found"].extend(errors)
        self.report["actions_taken"].append(f"Валидация диапазонов: {len(errors)} проблем")
        logger.info(f"Валидация диапазонов: {len(errors)} проблем найдено")
        return errors

    def validate_categories(self) -> list:
        expected = {
            "sex": ["Male", "Female"],
            "race": ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"],
            "income": ["<=50K", ">50K"],
        }
        errors = []
        for col, valid_values in expected.items():
            if col in self.df.columns:
                invalid = self.df[~self.df[col].isin(valid_values)]
                if len(invalid) > 0:
                    errors.append(f"Невалидные значения в '{col}': {invalid[col].unique()}")

        if errors:
            self.report["issues_found"].extend(errors)
        logger.info(f"Валидация категорий: {len(errors)} проблем найдено")
        return errors

    def generate_quality_report(self) -> dict:
        self.report["final_rows"] = len(self.df)
        self.report["final_cols"] = len(self.df.columns)
        self.report["rows_removed"] = self.report["initial_rows"] - self.report["final_rows"]
        self.report["removal_pct"] = round(
            self.report["rows_removed"] / self.report["initial_rows"] * 100, 2
        )

        if 'sex' in self.df.columns:
            self.report["sex_distribution"] = dict(self.df['sex'].value_counts())
        if 'race' in self.df.columns:
            self.report["race_distribution"] = dict(self.df['race'].value_counts())

        if 'income' in self.df.columns:
            self.report["income_distribution"] = dict(self.df['income'].value_counts())

        return self.report

    def get_clean_data(self) -> pd.DataFrame:
        return self.df


def run_cleaning(from_db: bool = True) -> tuple:
    logger.info("=" * 60)
    logger.info("ЗАПУСК ОЧИСТКИ ДАННЫХ")
    logger.info("=" * 60)
    start = datetime.now()

    if from_db:
        engine = create_engine(DB_URL)
        df = pd.read_sql_table(TABLE_RAW, engine)
        engine.dispose()
        logger.info(f"Данные загружены из БД: {len(df)} записей")
    else:
        raise ValueError("Данные должны быть загружены из БД (запустите ETL сначала)")

    cleaner = DataCleaner(df)

    missing = cleaner.check_missing_values()
    logger.info(f"Пропущенные значения: {missing}")

    cleaner.remove_duplicates()

    cleaner.handle_missing_values(strategy="drop")

    cleaner.validate_ranges()

    cleaner.validate_categories()

    report = cleaner.generate_quality_report()
    clean_df = cleaner.get_clean_data()

    engine = create_engine(DB_URL)
    clean_df.to_sql(TABLE_CLEAN, engine, if_exists='replace', index=False, method='multi', chunksize=1000)

    with engine.connect() as conn:
        count = conn.execute(text(f"SELECT COUNT(*) FROM {TABLE_CLEAN}")).scalar()
    engine.dispose()

    elapsed = (datetime.now() - start).total_seconds()

    logger.info("=" * 60)
    logger.info("ОТЧЁТ О КАЧЕСТВЕ ДАННЫХ")
    logger.info(f"  Исходных записей: {report['initial_rows']}")
    logger.info(f"  После очистки: {report['final_rows']}")
    logger.info(f"  Удалено: {report['rows_removed']} ({report['removal_pct']}%)")
    logger.info(f"  Проблемы: {report['issues_found']}")
    logger.info(f"  Действия: {report['actions_taken']}")
    logger.info(f"  Загружено в БД '{TABLE_CLEAN}': {count} записей")
    logger.info(f"  Время: {elapsed:.2f}с")
    logger.info("=" * 60)

    return clean_df, report


if __name__ == "__main__":
    clean_df, report = run_cleaning()
    print("\n=== QUALITY REPORT ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
