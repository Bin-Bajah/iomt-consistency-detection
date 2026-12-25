"""Open every application module and report errors."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), default_timeout=600).run()
for page in at.sidebar.radio[0].options:
    at.sidebar.radio[0].set_value(page).run()
    print(page, "->", [e.value for e in at.exception] or "ok", [e.value for e in at.error])
    if page.startswith(("3", "5")):
        at.button[0].click().run()
        print("   button ->", [e.value for e in at.exception] or "ok")
