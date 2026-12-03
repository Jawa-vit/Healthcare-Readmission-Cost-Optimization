"""Run the whole project in order:  python run_all.py

Stops at the first failing step. The tests run before the model so a data
problem is caught before anything is trained.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("Load raw data into SQLite", ["src/load_data.py"]),
    ("Clean data and run SQL queries", ["src/run_sql.py"]),
    ("Statistical tests, cost scenarios, charts", ["src/analysis.py"]),
    ("Data-quality and unit tests", ["-m", "pytest", "tests", "-q", "-p", "no:warnings"]),
    ("Risk model and targeting analysis", ["src/model.py"]),
    ("Build report.html", ["src/build_report.py"]),
]

for title, args in STEPS:
    print(f"\n=== {title} ===", flush=True)
    result = subprocess.run([sys.executable, *args], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"Step failed: {title}")
print("\nAll steps finished. Open report.html")
