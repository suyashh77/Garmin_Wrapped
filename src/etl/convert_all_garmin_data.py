import os
import fitparse
import pandas as pd
import traceback
import multiprocessing
import sqlite3
from pathlib import Path

# Configuration
BASE_DIR = Path(__file__).resolve().parents[2]
SOURCE_DIR = str(BASE_DIR)
RAW_DIR = str(BASE_DIR / "data" / "raw")
DB_PATH = str(BASE_DIR / "data" / "db" / "Garmin_Data.db")
SKIP_DIRS = {".venv", ".git", "__pycache__", "node_modules", "archive", "src"}


def find_files(start_dir, extension):
    found_files = []
    print(f"Scanning '{start_dir}' for {extension} files...")
    for root, dirs, files in os.walk(start_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for file in files:
            if file.lower().endswith(extension):
                found_files.append(os.path.join(root, file))
    return found_files


def parse_fit_file_safe(file_path):
    try:
        fitfile = fitparse.FitFile(file_path)

        # 1. Check for Session (Activity)
        session_data = {}
        for record in fitfile.get_messages("session"):
            for data_entry in record:
                session_data[data_entry.name] = data_entry.value
            if session_data:
                break

        if session_data:
            session_data["source_file"] = os.path.basename(file_path)
            # Create a clean unique ID from filename if needed? No, just use auto index
            return {"type": "activity", "data": session_data}

        # 2. Check for Monitoring
        monitoring_data = []
        for record in fitfile.get_messages("monitoring"):
            entry = {}
            for data_entry in record:
                entry[data_entry.name] = data_entry.value
            if entry:
                entry["source_file"] = os.path.basename(file_path)
                monitoring_data.append(entry)

        if monitoring_data:
            return {"type": "monitoring", "data": monitoring_data}

    except Exception:
        return None
    return None


def get_table_columns(conn, table_name):
    try:
        cursor = conn.execute(f"PRAGMA table_info({table_name})")
        return {row[1] for row in cursor.fetchall()}
    except Exception:
        return set()


def align_schema_and_write(conn, df, table_name):
    """
    Writes DataFrame to SQLite, adding columns if they don't exist.
    """
    if df.empty:
        return

    # Check if table exists
    existing_cols = get_table_columns(conn, table_name)

    if not existing_cols:
        # Table doesn't exist, create it via to_sql
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        return

    # Check for new columns
    new_cols = set(df.columns) - existing_cols

    if new_cols:
        # print(f"  Schema update: Adding {len(new_cols)} columns to {table_name}")
        for col in new_cols:
            try:
                # Determine type? SQLite is loose, TEXT is safe fallback,
                # or let SQLite handle affinity. But explicit ADD COLUMN needs a type usually?
                # SQLite allows just "ADD COLUMN colname" (defaulting via affinity?)
                # No, syntax is "ADD COLUMN column_definition".
                # We'll default to TEXT or REAL based on pandas dtype?
                # Simpler: just TEXT for flexibility or NUMERIC.
                conn.execute(f'ALTER TABLE {table_name} ADD COLUMN "{col}" TEXT')
            except Exception as e:
                print(f"  Alter Error ({col}): {e}")

    # Now write
    # Ensure columns match order? padding missing?
    # to_sql with 'append' handles reordering if columns exist.
    df.to_sql(table_name, conn, if_exists="append", index=False)


def db_writer(queue, db_path):
    conn = sqlite3.connect(db_path, timeout=30)  # Increased timeout
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")

    act_buffer = []
    mon_buffer = []

    while True:
        try:
            item = queue.get()
            if item == "KILL":
                break

            type_tag, data = item

            if type_tag == "activity":
                act_buffer.append(data)
            elif type_tag == "monitoring":
                mon_buffer.extend(data)

            # Flush
            if len(act_buffer) >= 500:
                try:
                    df = pd.DataFrame(act_buffer)
                    # Convert complex types to string
                    for col in df.columns:
                        if df[col].dtype == "object":
                            df[col] = df[col].astype(str)

                    align_schema_and_write(conn, df, "activities")
                    act_buffer = []
                except Exception as e:
                    print(f"Writer Error (Activity): {e}")
                    traceback.print_exc()

            if len(mon_buffer) >= 50000:
                try:
                    # print(f"Writer: Flushing {len(mon_buffer)} monitoring records...")
                    df = pd.DataFrame(mon_buffer)
                    for col in df.columns:
                        if df[col].dtype == "object":
                            df[col] = df[col].astype(str)

                    align_schema_and_write(conn, df, "monitoring")
                    mon_buffer = []
                except Exception as e:
                    print(f"Writer Error (Monitoring): {e}")
                    traceback.print_exc()

        except Exception as e:
            print(f"Writer Loop Error: {e}")

    # Final Flush
    if act_buffer:
        try:
            df = pd.DataFrame(act_buffer)
            for col in df.columns:
                if df[col].dtype == "object":
                    df[col] = df[col].astype(str)
            align_schema_and_write(conn, df, "activities")
        except Exception:
            pass

    if mon_buffer:
        try:
            print(f"Writer: Flushing final {len(mon_buffer)} monitoring records...")
            df = pd.DataFrame(mon_buffer)
            for col in df.columns:
                if df[col].dtype == "object":
                    df[col] = df[col].astype(str)
            align_schema_and_write(conn, df, "monitoring")
        except Exception:
            pass

    conn.close()


def worker(file_path, queue):
    res = parse_fit_file_safe(file_path)
    if res:
        queue.put((res["type"], res["data"]))


def process_fit_files_parallel(queue):
    print("\n--- Processing FIT Files (Parallel) ---")

    # Initialize DB (Clean Slate)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DROP TABLE IF EXISTS activities")
    conn.execute("DROP TABLE IF EXISTS monitoring")
    conn.close()

    fit_files = find_files(RAW_DIR, ".fit")
    total_files = len(fit_files)

    cpu_count = max(1, (os.cpu_count() or 2) - 1)
    print(f"Starting pool with {cpu_count} workers...")

    pool = multiprocessing.Pool(processes=cpu_count)
    results = pool.imap_unordered(parse_fit_file_safe, fit_files, chunksize=10)

    for i, res in enumerate(results):
        if i % 500 == 0:
            print(f"Processed {i}/{total_files} files ({(i/total_files)*100:.1f}%)")
        if res:
            queue.put((res["type"], res["data"]))

    pool.close()
    pool.join()


def main():
    manager = multiprocessing.Manager()
    queue = manager.Queue()

    writer_p = multiprocessing.Process(target=db_writer, args=(queue, DB_PATH))
    writer_p.start()

    try:
        process_fit_files_parallel(queue)
    except Exception as e:
        print(f"Main Error: {e}")
    finally:
        queue.put("KILL")
        writer_p.join()
        print("Conversion Complete.")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
