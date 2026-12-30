from pathlib import Path
import sys
import runpy

APP_DIR = Path(__file__).resolve().parent / "Coffee_Cherry_Analyzer_Streamlit"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

runpy.run_path(
    str(APP_DIR / "streamlit_app.py"),
    run_name="__main__"
)
