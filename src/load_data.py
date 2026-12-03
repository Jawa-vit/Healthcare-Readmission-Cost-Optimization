"""Step 1: load the raw CSV into a SQLite database.

Downloads the public "Diabetes 130-US hospitals (1999-2008)" dataset from the
UCI Machine Learning Repository if it is not already in data/raw, then loads it
unchanged into the table `encounters_raw`. All cleaning happens later in SQL
(sql/00_clean_encounters.sql) so that every cleaning rule is visible in one place.
"""
import sqlite3
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CSV_PATH = RAW_DIR / "diabetic_data.csv"
DB_PATH = ROOT / "data" / "readmissions.db"
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)


def download_if_missing() -> None:
    if CSV_PATH.exists():
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "dataset.zip"
    print(f"Downloading dataset from {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW_DIR)


def main() -> None:
    download_if_missing()

    # The file marks missing values with "?". The text "None" in the A1Cresult
    # and max_glu_serum columns means "test not done", which is real
    # information, so pandas must not turn it into a missing value.
    df = pd.read_csv(
        CSV_PATH,
        na_values=["?"],
        keep_default_na=False,
        dtype={"diag_1": str, "diag_2": str, "diag_3": str, "payer_code": str},
    )
    df.columns = [c.replace("-", "_") for c in df.columns]

    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("encounters_raw", conn, if_exists="replace", index=False)
        n = conn.execute("SELECT COUNT(*) FROM encounters_raw").fetchone()[0]

    print(f"Loaded {n:,} rows and {len(df.columns)} columns into {DB_PATH.name}")


if __name__ == "__main__":
    main()
