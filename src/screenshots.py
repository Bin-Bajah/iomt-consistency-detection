"""Take one screenshot of each application module (app must be running on port 8501)."""
import time
from playwright.sync_api import sync_playwright
from config import RESULTS

PAGES = ["1. Dataset exploration", "2. Experimental configuration", "3. Model evaluation",
         "4. Consistency analysis", "5. Explainability (SHAP)", "6. Statistical analysis",
         "7. Literature comparison", "8. New record prediction", "9. Export results"]

def settle(page):
    time.sleep(3)
    page.wait_for_function("!document.querySelector('[data-testid=stStatusWidget]')", timeout=600000)
    time.sleep(2)

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.goto("http://localhost:8501"); settle(page)
    for i, name in enumerate(PAGES, 1):
        page.get_by_text(name, exact=True).first.click(); settle(page)
        if i == 5:
            page.get_by_role("button", name="Explain").click(); settle(page)
            page.get_by_role("button", name="Explain").scroll_into_view_if_needed()
        if i == 8:
            page.locator("input[type=file]").set_input_files("/tmp/new_records.csv"); settle(page)
        page.screenshot(path=str(RESULTS / "screenshots" / f"module{i}.png"))
        errors = page.locator("[data-testid=stException]").count()
        print(name, "errors:", errors, flush=True)
    browser.close()
