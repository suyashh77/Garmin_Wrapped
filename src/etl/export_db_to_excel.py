import sqlite3
import pandas as pd
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "db" / "Garmin Data Cleaned.db"
EXPORT_PATH = BASE_DIR / "data" / "raw" / "Garmin_Full_Export.xlsx"


def export_db():
    print(f"Connecting to {DB_PATH}...")
    conn = sqlite3.connect(DB_PATH)

    # Get all tables
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [x[0] for x in cursor.fetchall()]

    print(f"Found {len(tables)} tables. Exporting to {EXPORT_PATH}...")

    # Create Excel Writer
    # using engine='openpyxl' mode='w'
    with pd.ExcelWriter(EXPORT_PATH, engine="openpyxl") as writer:
        for i, table in enumerate(tables):
            try:
                print(f"  Exporting {table}...", end=" ", flush=True)
                df = pd.read_sql(f'SELECT * FROM "{table}"', conn)

                # Excel sheet names must be <= 31 chars
                sheet_name = table
                if len(sheet_name) > 31:
                    sheet_name = sheet_name[:31]

                # Handle duplicate sheet names if truncation causes collision
                count = 1
                base_name = sheet_name
                while sheet_name in writer.book.sheetnames:
                    suffix = str(count)
                    trim_len = 31 - len(suffix)
                    sheet_name = base_name[:trim_len] + suffix
                    count += 1

                if df.empty:
                    # Write empty df with columns if possible, or just skip
                    df.to_excel(writer, sheet_name=sheet_name, index=False)
                    print(f"Done (Empty, {len(df.columns)} cols)")
                else:
                    df.to_excel(writer, sheet_name=sheet_name, index=False)
                    print(f"Done ({len(df)} rows)")

            except Exception as e:
                print(f"FAILED: {e}")

    conn.close()
    print(f"\nExport complete: {EXPORT_PATH}")


if __name__ == "__main__":
    export_db()
