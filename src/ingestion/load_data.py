"""
Garmin Data Ingestion Layer
Loads and normalizes all tables from Garmin Data Cleaned.db into clean DataFrames.
This layer is the only place that knows about table names and raw column names.
Everything downstream works with the normalized DataFrames returned here.
"""

import sqlite3
import pandas as pd
import ast
import json
from datetime import datetime


def load_all(db_path: str) -> dict[str, pd.DataFrame]:
    """
    Main entry point. Connects to the Garmin DB and returns all normalized DataFrames.

    Returns:
        {
            'profile':    single-row DataFrame with user info
            'wellness':   daily wellness data (steps, calories, HR)
            'sleep':      nightly sleep data (duration, stages)
            'activities': per-activity data (runs, rides, etc.)
            'records':    personal records
        }
    """
    conn = sqlite3.connect(db_path)

    try:
        data = {
            "profile": _load_profile(conn),
            "wellness": _load_wellness(conn),
            "sleep": _load_sleep(conn),
            "activities": _load_activities(conn),
            "records": _load_personal_records(conn),
        }
    finally:
        conn.close()

    return data


# ─────────────────────────────────────────────────────────────────────────────
# PROFILE
# ─────────────────────────────────────────────────────────────────────────────


def _load_profile(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load user profile: name, gender, birth date, height, weight."""
    # user_profile has firstName, gender, birthDate (e.g. '2003-04-10')
    profile = pd.read_sql(
        "SELECT firstName, gender, birthDate FROM user_profile LIMIT 1", conn
    )

    # Pull height/weight from biometric table (dynamic table name)
    # height is in cm (e.g. 165.1), weight is in grams (e.g. 66042 → /1000 = 66.0 kg)
    try:
        bio_tables = pd.read_sql(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%userBioMetricProfileData' ORDER BY name DESC",
            conn,
        )
        if not bio_tables.empty:
            bio = pd.read_sql(
                f'SELECT height, weight FROM "{bio_tables["name"].iloc[0]}"', conn
            )
            profile["height_cm"] = (
                round(float(bio["height"].iloc[0]), 1) if not bio.empty else None
            )
            profile["weight_kg"] = (
                round(float(bio["weight"].iloc[0]) / 1000, 1) if not bio.empty else None
            )
        else:
            profile["height_cm"] = None
            profile["weight_kg"] = None
    except Exception:
        profile["height_cm"] = None
        profile["weight_kg"] = None

    # Compute age from birthDate
    if (
        not profile.empty
        and "birthDate" in profile.columns
        and pd.notna(profile["birthDate"].iloc[0])
    ):
        birth = pd.to_datetime(profile["birthDate"].iloc[0])
        profile["age"] = (datetime.now() - birth).days // 365

        # Age band for population comparisons
        age = profile["age"].iloc[0]
        if age < 25:
            profile["age_band"] = "18-25"
        elif age < 35:
            profile["age_band"] = "26-35"
        elif age < 45:
            profile["age_band"] = "36-45"
        elif age < 55:
            profile["age_band"] = "46-55"
        else:
            profile["age_band"] = "56+"
    else:
        profile["age"] = None
        profile["age_band"] = "26-35"  # fallback

    return profile


# ─────────────────────────────────────────────────────────────────────────────
# WELLNESS (Daily)
# ─────────────────────────────────────────────────────────────────────────────


def _load_wellness(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Union all UDSFile_* tables into one normalized wellness DataFrame.
    One row per calendar date.
    """
    cursor = conn.cursor()
    tables = cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'UDSFile_%' ORDER BY name"
    ).fetchall()

    if not tables:
        return pd.DataFrame()

    frames = []
    for (table,) in tables:
        try:
            df = pd.read_sql(
                f"""
                SELECT
                    calendarDate                    AS date,
                    totalSteps                      AS steps,
                    dailyStepGoal                   AS step_goal,
                    totalKilocalories               AS total_cals,
                    activeKilocalories              AS active_cals,
                    bmrKilocalories                 AS resting_cals,
                    restingHeartRate                AS resting_hr,
                    maxHeartRate                    AS max_hr,
                    minHeartRate                    AS min_hr,
                    highlyActiveSeconds             AS highly_active_secs,
                    activeSeconds                   AS active_secs,
                    moderateIntensityMinutes        AS moderate_intensity_mins,
                    vigorousIntensityMinutes        AS vigorous_intensity_mins,
                    totalDistanceMeters             AS distance_meters,
                    floorsAscendedInMeters          AS floors_ascended
                FROM "{table}"
                WHERE calendarDate IS NOT NULL
            """,
                conn,
            )
            frames.append(df)
        except Exception as e:
            print(f"Warning: skipping {table}: {e}")

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    # Normalize dates and deduplicate (keep row with most steps if dupes)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "steps"], ascending=[True, False])
    df = df.drop_duplicates(subset="date", keep="first")
    df = df.sort_values("date").reset_index(drop=True)

    # Derived columns
    df["day_of_week"] = df["date"].dt.day_name()  # Monday, Tuesday ...
    df["dow_num"] = df["date"].dt.dayofweek  # 0=Mon, 6=Sun
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["month_name"] = df["date"].dt.strftime("%B")
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["hit_goal"] = (df["steps"] >= df["step_goal"]) & (df["step_goal"] > 0)
    df["is_weekend"] = df["dow_num"] >= 5

    # Coerce numerics
    numeric_cols = [
        "steps",
        "step_goal",
        "total_cals",
        "active_cals",
        "resting_cals",
        "resting_hr",
        "max_hr",
        "min_hr",
        "highly_active_secs",
        "active_secs",
        "moderate_intensity_mins",
        "vigorous_intensity_mins",
        "distance_meters",
        "floors_ascended",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Filter out clearly bad HR readings (0 or >250)
    df.loc[df["resting_hr"] <= 0, "resting_hr"] = None
    df.loc[df["resting_hr"] > 250, "resting_hr"] = None
    df.loc[df["max_hr"] <= 0, "max_hr"] = None

    return df


# ─────────────────────────────────────────────────────────────────────────────
# SLEEP
# ─────────────────────────────────────────────────────────────────────────────


def _load_sleep(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Union all *_sleepData tables into one normalized sleep DataFrame.
    Filters out UNCONFIRMED and OFF_WRIST records.
    """
    cursor = conn.cursor()
    # Sleep tables match pattern: YYYY_MM_DD_YYYY_MM_DD_USERID_sleepData
    tables = cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%sleepData' ORDER BY name"
    ).fetchall()

    if not tables:
        return pd.DataFrame()

    frames = []
    for (table,) in tables:
        try:
            df = pd.read_sql(
                f"""
                SELECT
                    calendarDate,
                    sleepStartTimestampGMT          AS start,
                    sleepEndTimestampGMT            AS end,
                    sleepWindowConfirmationType     AS confirmation_type,
                    deepSleepSeconds                AS deep_secs,
                    lightSleepSeconds               AS light_secs,
                    awakeSleepSeconds               AS awake_secs,
                    unmeasurableSeconds             AS unmeasurable_secs
                FROM "{table}"
            """,
                conn,
            )
            frames.append(df)
        except Exception as e:
            print(f"Warning: skipping {table}: {e}")

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    # Filter: only confirmed sleep records
    valid_types = ["ENHANCED_CONFIRMED", "AUTO_CONFIRMED", "CONFIRMED"]
    df = df[df["confirmation_type"].isin(valid_types)].copy()

    if df.empty:
        return df

    # Parse timestamps - stored as strings like '2019-05-07T16:30:00.0'
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    df["date"] = pd.to_datetime(df["calendarDate"], errors="coerce")

    # Compute duration
    df["duration_hrs"] = (df["end"] - df["start"]).dt.total_seconds() / 3600

    # Convert stage seconds to hours
    for col in ["deep_secs", "light_secs", "awake_secs", "unmeasurable_secs"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["deep_hrs"] = df["deep_secs"] / 3600
    df["light_hrs"] = df["light_secs"] / 3600
    df["awake_hrs"] = df["awake_secs"] / 3600

    # Sleep efficiency: time asleep / total time in bed
    df["sleep_secs"] = df["deep_secs"].fillna(0) + df["light_secs"].fillna(0)
    df["total_secs"] = df["sleep_secs"] + df["awake_secs"].fillna(0)
    df["efficiency"] = (
        df["sleep_secs"] / df["total_secs"].replace(0, None) * 100
    ).round(1)

    # Bedtime hour (local approximation - subtract 5hrs from GMT for EST)
    df["bedtime_hour"] = (df["start"].dt.hour - 5) % 24
    df["wake_hour"] = (df["end"].dt.hour - 5) % 24

    # Day of week of the SLEEP NIGHT (not the calendar date)
    df["day_of_week"] = df["date"].dt.day_name()
    df["dow_num"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["next_date"] = df["date"] + pd.Timedelta(days=1)

    # Filter: only plausible sleep durations (1-14 hrs)
    df = df[(df["duration_hrs"] >= 1) & (df["duration_hrs"] <= 14)]

    # Deduplicate by date, keep longest sleep
    df = df.sort_values(["date", "duration_hrs"], ascending=[True, False])
    df = df.drop_duplicates(subset="date", keep="first")
    df = df.sort_values("date").reset_index(drop=True)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# ACTIVITIES
# ─────────────────────────────────────────────────────────────────────────────


def _load_activities(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Parse the summarizedActivities JSON blob into a flat DataFrame.
    Each row is one activity (run, ride, swim, etc.).
    """
    cursor = conn.cursor()
    tables = cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%summarizedActivities' ORDER BY name"
    ).fetchall()

    if not tables:
        return pd.DataFrame()

    all_activities = []

    for (table,) in tables:
        try:
            row = pd.read_sql(f'SELECT summarizedActivitiesExport FROM "{table}"', conn)
            if row.empty:
                continue

            blob = row["summarizedActivitiesExport"].iloc[0]
            if not blob:
                continue

            # Parse the Python list string
            try:
                activities = ast.literal_eval(blob)
            except Exception:
                try:
                    activities = json.loads(blob)
                except Exception:
                    continue

            all_activities.extend(activities)
        except Exception as e:
            print(f"Warning: skipping {table}: {e}")

    if not all_activities:
        return pd.DataFrame()

    df = pd.DataFrame(all_activities)

    # Normalize key columns
    # startTimeGmt is milliseconds epoch
    if "startTimeGmt" in df.columns:
        df["date"] = pd.to_datetime(df["startTimeGmt"], unit="ms", errors="coerce")
    elif "beginTimestamp" in df.columns:
        df["date"] = pd.to_datetime(df["beginTimestamp"], unit="ms", errors="coerce")

    # Duration: milliseconds → minutes
    if "duration" in df.columns:
        df["duration_mins"] = pd.to_numeric(df["duration"], errors="coerce") / 60000

    # Distance: meters → km and miles
    if "distance" in df.columns:
        df["distance_m"] = pd.to_numeric(df["distance"], errors="coerce")
        df["distance_km"] = df["distance_m"] / 1000
        df["distance_mi"] = df["distance_m"] / 1609.34

    # HR
    df["avg_hr"] = pd.to_numeric(
        df.get("avgHr", pd.Series(index=df.index, dtype=float)), errors="coerce"
    )
    df["max_hr"] = pd.to_numeric(
        df.get("maxHr", pd.Series(index=df.index, dtype=float)), errors="coerce"
    )
    df["min_hr"] = pd.to_numeric(
        df.get("minHr", pd.Series(index=df.index, dtype=float)), errors="coerce"
    )

    # Calories
    df["calories"] = pd.to_numeric(
        df.get("calories", pd.Series(index=df.index, dtype=float)), errors="coerce"
    )

    # Speed: cm/ms → min/km pace
    if "avgSpeed" in df.columns:
        df["avg_speed_ms"] = pd.to_numeric(df["avgSpeed"], errors="coerce")
        # pace in min/km: 1000 / (speed_m/s * 60)
        df["pace_min_km"] = (1000 / (df["avg_speed_ms"] * 60)).where(
            df["avg_speed_ms"] > 0
        )

    # Activity type
    df["activity_type"] = df.get(
        "activityType", pd.Series(index=df.index, dtype=str)
    ).fillna("unknown")
    df["sport_type"] = df.get("sportType", pd.Series(index=df.index, dtype=str)).fillna(
        "unknown"
    )

    # Personal record flag
    df["is_pr"] = df.get("pr", pd.Series(index=df.index, dtype=bool)).fillna(False)

    # Location
    df["location"] = df.get("locationName", pd.Series(index=df.index, dtype=str))

    # Day/time features
    if "date" in df.columns:
        df["day_of_week"] = df["date"].dt.day_name()
        df["dow_num"] = df["date"].dt.dayofweek
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year
        df["hour"] = df["date"].dt.hour

    # HR time in zones (already in milliseconds)
    for i in range(7):
        col = f"hrTimeInZone_{i}"
        if col in df.columns:
            df[f"hr_zone_{i}_mins"] = pd.to_numeric(df[col], errors="coerce") / 60000

    # Filter out activities with no useful data
    df = df[df["date"].notna()]
    df = df.sort_values("date").reset_index(drop=True)

    # Deduplicate by activityId
    if "activityId" in df.columns:
        df = df.drop_duplicates(subset="activityId", keep="first")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# PERSONAL RECORDS
# ─────────────────────────────────────────────────────────────────────────────


def _load_personal_records(conn: sqlite3.Connection) -> pd.DataFrame:
    """Parse personal records JSON into a flat DataFrame."""
    cursor = conn.cursor()
    tables = cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%personalRecord' ORDER BY name"
    ).fetchall()

    if not tables:
        return pd.DataFrame()

    all_records = []
    for (table,) in tables:
        try:
            row = pd.read_sql(f'SELECT personalRecords FROM "{table}"', conn)
            if row.empty:
                continue
            blob = row["personalRecords"].iloc[0]
            if blob:
                try:
                    records = ast.literal_eval(blob)
                except Exception:
                    records = json.loads(blob)
                all_records.extend(records)
        except Exception:
            pass

    if not all_records:
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    if "prStartTimeGMT" in df.columns:
        df["date"] = pd.to_datetime(df["prStartTimeGMT"], errors="coerce")

    # Only current (non-superseded) records
    if "current" in df.columns:
        df = df[df["current"] == True].copy()

    return df


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────────────────────────────────────


def get_db_date_range(wellness: pd.DataFrame) -> tuple[str, str]:
    """Return (earliest_date, latest_date) from wellness data."""
    if wellness.empty:
        return ("N/A", "N/A")
    return (
        wellness["date"].min().strftime("%Y-%m-%d"),
        wellness["date"].max().strftime("%Y-%m-%d"),
    )


def filter_year(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Filter DataFrame to a specific year."""
    if "year" not in df.columns:
        return df
    return df[df["year"] == year].copy()


def print_summary(data: dict) -> None:
    """Quick diagnostic print of what was loaded."""
    print("=" * 50)
    print("GARMIN DATA LOAD SUMMARY")
    print("=" * 50)

    profile = data["profile"]
    if not profile.empty:
        print(f"User:     {profile['firstName'].iloc[0]}")
        print(f"Gender:   {profile['gender'].iloc[0]}")
        print(f"Age:      {profile.get('age', pd.Series([None])).iloc[0]}")

    wellness = data["wellness"]
    if not wellness.empty:
        print(f"\nWellness: {len(wellness)} days")
        print(
            f"  Range:  {wellness['date'].min().date()} → {wellness['date'].max().date()}"
        )
        print(f"  Steps:  avg {wellness['steps'].mean():.0f} / day")
        print(f"  Resting HR: avg {wellness['resting_hr'].mean():.1f} bpm")

    sleep = data["sleep"]
    if not sleep.empty:
        print(f"\nSleep:    {len(sleep)} nights")
        print(f"  Avg duration: {sleep['duration_hrs'].mean():.1f} hrs")

    activities = data["activities"]
    if not activities.empty:
        print(f"\nActivities: {len(activities)} total")
        type_counts = activities["activity_type"].value_counts().head(5)
        for atype, count in type_counts.items():
            print(f"  {atype}: {count}")

    records = data["records"]
    if not records.empty:
        print(f"\nPersonal Records: {len(records)}")
        if "personalRecordType" in records.columns:
            for _, r in records.iterrows():
                print(f"  {r['personalRecordType']}: {r['value']}")

    print("=" * 50)


if __name__ == "__main__":
    import sys

    db_path = sys.argv[1] if len(sys.argv) > 1 else "data/db/Garmin Data Cleaned.db"
    data = load_all(db_path)
    print_summary(data)
