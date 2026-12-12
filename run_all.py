import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.etl.pipeline import run_pipeline
from src.cleaning.cleaner import run_cleaning
from src.eda.analysis import load_and_analyze
from src.ml.model import BiasAwareModel
from src.ml.bias_detector import BiasDetector
from configs.config import SENSITIVE_FEATURES


def main():
    print("=" * 60)
    print("  AI ETHICS DASHBOARD — ПОЛНЫЙ ЗАПУСК ПАЙПЛАЙНА")
    print("=" * 60)

    print("\n📥 ШАГ 1: ETL Pipeline (CSV → PostgreSQL)")
    print("-" * 40)
    df_raw = run_pipeline()

    print("\n🧹 ШАГ 2: Очистка и валидация данных")
    print("-" * 40)
    clean_df, quality_report = run_cleaning()

    print("\n📊 ШАГ 3: Исследовательский анализ (EDA)")
    print("-" * 40)
    analyzer = load_and_analyze()

    print("\n🤖 ШАГ 4: Обучение модели")
    print("-" * 40)
    model = BiasAwareModel()
    metrics = model.run_full_pipeline()

    print("\n⚠️ ШАГ 5: Обнаружение предвзятости")
    print("-" * 40)
    y_pred = model.get_predictions()
    detector = BiasDetector(model.y_test, y_pred, model.sensitive_test)
    bias_report = detector.full_bias_report()

    print("\n" + "=" * 60)
    print("  ИТОГИ")
    print("=" * 60)
    print(f"\n📊 Данные: {len(clean_df)} записей в БД")
    print(f"\n🤖 Модель:")
    for k, v in metrics.items():
        print(f"   {k}: {v}")
    print(f"\n⚠️ Bias Report:")
    for feature, report in bias_report.items():
        di = report.get('disparate_impact', 'N/A')
        status = "⚠️ ДИСКРИМИНАЦИЯ" if di != 'N/A' and di < 0.8 else "✅ OK"
        print(f"   {feature}: DI={di} {status}")

    print(f"\n✅ Все этапы завершены!")
    print(f"\n🚀 Запустите дашборд командой:")
    print(f"   streamlit run src/dashboard/app.py")


if __name__ == "__main__":
    main()
