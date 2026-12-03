"""Step 2: run every SQL file in sql/ and save each result as a CSV.

00_clean_encounters.sql builds the analysis table. Every other file is one
SELECT statement; its result is printed and saved to outputs/tables/.
"""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "readmissions.db"
SQL_DIR = ROOT / "sql"
TABLE_DIR = ROOT / "outputs" / "tables"


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        for sql_file in sorted(SQL_DIR.glob("*.sql")):
            sql = sql_file.read_text(encoding="utf-8")
            if sql_file.name.startswith("00_"):
                conn.executescript(sql)
                n = conn.execute("SELECT COUNT(*) FROM encounters_clean").fetchone()[0]
                print(f"{sql_file.name}: built encounters_clean with {n:,} patients\n")
                continue
            result = pd.read_sql_query(sql, conn)
            result.to_csv(TABLE_DIR / f"{sql_file.stem}.csv", index=False)
            print(f"--- {sql_file.name} ---")
            print(result.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
