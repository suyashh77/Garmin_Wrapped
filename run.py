#!/usr/bin/env python3
"""
Garmin Wrapped — single command launcher.

Usage (from the Garmin_Data/ project root):
    python run.py

Set DB path if needed:
    set GARMIN_DB_PATH=C:\\path\\to\\your.db
    python run.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent  # Garmin_Data/
SRC_DIR = PROJECT_ROOT / "src"
UI_SCRIPT = SRC_DIR / "app" / "wrapped_ui.py"


def resolve_db() -> str:
    env_path = os.environ.get("GARMIN_DB_PATH")
    if env_path:
        return env_path
    candidate = PROJECT_ROOT / "data" / "db" / "Garmin Data Cleaned.db"
    return str(candidate)


def main() -> None:
    db_path = resolve_db()

    if not Path(db_path).exists():
        print(f"[ERROR] DB not found: {db_path}")
        print("Set GARMIN_DB_PATH environment variable to the correct path.")
        sys.exit(1)

    print(f"[OK] DB: {db_path}")
    print(f"[OK] UI: {UI_SCRIPT}")
    print("Launching Garmin Wrapped...\n")

    env = os.environ.copy()
    env["GARMIN_DB_PATH"] = db_path
    # Add PROJECT_ROOT to PYTHONPATH so `src.*` works
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in [str(PROJECT_ROOT), existing] if p)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(UI_SCRIPT),
            "--server.headless",
            "false",
            "--browser.gatherUsageStats",
            "false",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
