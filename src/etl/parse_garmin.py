from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import fitparse
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_ZIP_PATH = (
    BASE_DIR / "DI_CONNECT" / "DI-Connect-Uploaded-Files" / "UploadedFiles_0-_Part1.zip"
)
DEFAULT_EXTRACT_DIR = BASE_DIR / "data" / "raw" / "extracted_fit_files"
DEFAULT_OUTPUT_EXCEL = BASE_DIR / "data" / "raw" / "Garmin_Activities.xlsx"


def unzip_files(zip_path: Path, extract_to: Path) -> list[Path]:
    """Extract .fit files from the archive."""
    print(f"Unzipping {zip_path} to {extract_to}...")
    extract_to.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        fit_files = [f for f in zip_ref.namelist() if f.lower().endswith(".fit")]
        zip_ref.extractall(extract_to, members=fit_files)
        print(f"Extracted {len(fit_files)} FIT files.")

    return [extract_to / f for f in fit_files]


def parse_fit_file(file_path: Path) -> dict | None:
    """Parse one FIT file and return summary data from the session message."""
    try:
        fitfile = fitparse.FitFile(str(file_path))
        data: dict = {}

        for record in fitfile.get_messages("session"):
            for data_entry in record:
                data[data_entry.name] = data_entry.value
            if data:
                break

        return data if data else None
    except Exception as exc:
        print(f"Error parsing {file_path}: {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract and parse Garmin FIT files into Excel."
    )
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--extract-dir", type=Path, default=DEFAULT_EXTRACT_DIR)
    parser.add_argument("--output-excel", type=Path, default=DEFAULT_OUTPUT_EXCEL)
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    fit_files_paths = unzip_files(args.zip_path, args.extract_dir)

    if args.max_files:
        fit_files_paths = fit_files_paths[: args.max_files]
        print(f"Limiting to first {args.max_files} files.")

    print("Parsing FIT files...")
    all_activities: list[dict] = []
    total = len(fit_files_paths)

    for i, file_path in enumerate(fit_files_paths):
        if i % 50 == 0:
            print(
                f"Processed {i}/{total} files; found {len(all_activities)} activities so far."
            )
            sys.stdout.flush()

        activity_data = parse_fit_file(file_path)
        if activity_data:
            activity_data["source_file"] = file_path.name
            all_activities.append(activity_data)

    print(f"Parsed {len(all_activities)} activities.")

    if not all_activities:
        print("No activities found.")
        return

    df = pd.DataFrame(all_activities)

    columns_of_interest = [
        "start_time",
        "sport",
        "sub_sport",
        "total_timer_time",
        "total_elapsed_time",
        "total_distance",
        "total_calories",
        "avg_speed",
        "max_speed",
        "avg_heart_rate",
        "max_heart_rate",
        "avg_cadence",
        "total_ascent",
        "total_descent",
        "source_file",
    ]

    existing_cols = [c for c in columns_of_interest if c in df.columns]
    other_cols = [c for c in df.columns if c not in existing_cols]
    df = df[existing_cols + other_cols]

    if "avg_speed" in df.columns:
        df["avg_speed_kmh"] = df["avg_speed"] * 3.6
    if "max_speed" in df.columns:
        df["max_speed_kmh"] = df["max_speed"] * 3.6
    if "total_distance" in df.columns:
        df["total_distance_km"] = df["total_distance"] / 1000.0

    args.output_excel.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {args.output_excel}...")
    df.to_excel(args.output_excel, index=False)
    print("Done.")


if __name__ == "__main__":
    main()
