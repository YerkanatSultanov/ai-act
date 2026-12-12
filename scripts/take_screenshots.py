"""
Автоматический сбор скриншотов всех страниц дашборда + Swagger.
Использует Chromium с retina-разрешением.
"""

from playwright.sync_api import sync_playwright
import time
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "screenshots")
os.makedirs(OUT_DIR, exist_ok=True)


def click_sidebar_nav(page, label: str) -> None:
    """Streamlit sidebar — radio button с заданным label."""
    page.click(f'label:has-text("{label}")')
    time.sleep(2.5)


def take_full_page(page, filename: str) -> None:
    path = os.path.join(OUT_DIR, filename)
    page.screenshot(path=path, full_page=True, type="png", omit_background=False)
    size = os.path.getsize(path) / 1024
    print(f"  saved: {filename} ({size:.0f} KB)")


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        # 1920x1080 viewport + DPR=2 для retina-качества (фактически 3840x2160)
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            device_scale_factor=2,
        )
        page = context.new_page()

        # ---------------- Streamlit Dashboard ----------------
        print("=== Dashboard ===")
        page.goto("http://localhost:8501", wait_until="networkidle")
        time.sleep(5)

        # Главная — Data Overview
        take_full_page(page, "01_data_overview.png")

        # ML Model
        click_sidebar_nav(page, "ML Model")
        time.sleep(2)
        take_full_page(page, "02_ml_model.png")

        # Bias Detection
        click_sidebar_nav(page, "Bias Detection")
        time.sleep(2)
        take_full_page(page, "03_bias_detection.png")

        # Debiasing
        click_sidebar_nav(page, "Debiasing")
        time.sleep(3)
        # Кликнем «Apply Debiasing» чтобы показать результат
        try:
            page.click('button:has-text("Apply Debiasing")', timeout=5000)
            time.sleep(8)
        except Exception as e:
            print(f"  warn debias: {e}")
        take_full_page(page, "04_debiasing.png")

        # SHAP Analysis
        click_sidebar_nav(page, "SHAP Analysis")
        time.sleep(5)
        take_full_page(page, "05_shap_analysis.png")

        # Before / After
        click_sidebar_nav(page, "Before / After")
        time.sleep(3)
        take_full_page(page, "06_before_after.png")

        # Ethical Assessment ⭐
        click_sidebar_nav(page, "Ethical Assessment")
        time.sleep(3)
        try:
            page.click('button:has-text("Запустить оценку")', timeout=5000)
            print("  ждём расчёт оценки (~60-120 сек)...")
            page.wait_for_function(
                "() => document.querySelectorAll('.js-plotly-plot').length >= 4",
                timeout=240000,
            )
            time.sleep(6)
            print("  4 gauge-чарта появились")
        except Exception as e:
            print(f"  warn: {e}")
        take_full_page(page, "07_ethical_assessment.png")

        # ---------------- Swagger ----------------
        print("=== Swagger ===")
        page.goto("http://localhost:8000/docs", wait_until="networkidle")
        time.sleep(4)
        take_full_page(page, "08_swagger.png")

        # ---------------- Risk Score JSON в Swagger ----------------
        print("=== Risk Score endpoint ===")
        # Найти и кликнуть GET /api/risk-score
        page.evaluate("""() => {
            const summaries = document.querySelectorAll('span.opblock-summary-path');
            for (const s of summaries) {
                if (s.innerText.includes('/api/risk-score')) {
                    s.click();
                    return;
                }
            }
        }""")
        time.sleep(2)
        # Кликнуть Try it out
        try:
            page.click('button:has-text("Try it out")', timeout=5000)
            time.sleep(1)
            page.click('button:has-text("Execute")', timeout=5000)
            time.sleep(3)
            take_full_page(page, "09_risk_score_response.png")
        except Exception as e:
            print(f"  warn risk-score: {e}")

        browser.close()
        print("\n✅ Все скриншоты сохранены в docs/screenshots/")


if __name__ == "__main__":
    main()
