"""
generate_wrapped.py — Insight Engine Orchestrator
Wires together all pipeline layers in order:
  1. Load → 2. Decompose → 3. Compute Tiers → 4. Score → 5. Rank (MMR) → 6. Order → 7. LLM Generate → 8. Write JSON
"""

from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import pandas as pd

#  Engine modules
from .insight import Insight, PersonalityInsight
from .decompose import run_decomposition
from .ranking import select_slides
from .generate import order_insights, generate_slides_llm

#  Tier functions
from .tier1_anomaly import (
    compute_peak_hr_context,
    compute_rhr_trend,
    compute_best_streak,
    compute_worst_sleep,
    compute_sleep_step_correlation,
    compute_activity_trend,
    compute_best_step_day,
)
from .tier1_seasonality import (
    compute_best_day_of_week,
    compute_seasonal_rhythm,
    compute_sleep_day_pattern,
)
from .tier2_personality import (
    classify_activity_type,
    classify_sleep_type,
    classify_heart_type,
    classify_consistency_type,
)
from .tier3_and_4 import (
    compute_steps_landmark,
    compute_sleep_vs_recommended,
    compute_rhr_vs_population,
    compute_calorie_summary,
    compute_sleep_step_prediction,
    compute_best_month_pattern,
    compute_vo2max_trend,
    compute_best_activity,
    compute_activity_type_breakdown,
)

# ── Data ingestion ───────────────────────────────────────────────────────────
import sys as _sys

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])  # Garmin_Data/
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

from src.ingestion.load_data import load_all  # noqa: E402

# =============================================================================
# DEFAULT PATHS
# =============================================================================
_THIS_DIR = Path(__file__).resolve().parent
DB_PATH = os.environ.get(
    "GARMIN_DB_PATH", str(Path(_PROJECT_ROOT) / "data" / "db" / "Garmin Data Cleaned.db")
)
OUTPUT_PATH = str(_THIS_DIR / "wrapped.json")


# =============================================================================
# STRUCTURAL CARDS
# =============================================================================


def _build_intro(data: dict, content_slide_count: int = 7) -> Insight:
    """Build the intro card with date range, coverage, activity stats."""
    user_name = ""
    if not data.get("profile", pd.DataFrame()).empty:
        for col in ("firstName", "display_name"):
            try:
                val = str(data["profile"][col].iloc[0] or "").strip()
                if val and val.lower() != "none":
                    user_name = val
                    break
            except Exception:
                continue

    wellness: pd.DataFrame = data.get("wellness", pd.DataFrame())
    sleep: pd.DataFrame = data.get("sleep", pd.DataFrame())
    activities: pd.DataFrame = data.get("activities", pd.DataFrame())

    # ── Target year / date range and coverage ────────────────────────────────
    target_year = data.get("target_year")

    if not wellness.empty:
        start_date = wellness["date"].min()
        end_date = wellness["date"].max()
        total_days_tracked = len(wellness)

        if target_year is not None:
            # Coverage against full calendar year
            span_days = 366 if target_year % 4 == 0 else 365
            coverage_pct = round(total_days_tracked / span_days * 100, 1)
        else:
            span_days = (end_date - start_date).days + 1
            coverage_pct = round(total_days_tracked / max(span_days, 1) * 100, 1)

        start_str = start_date.strftime("%b %d, %Y")
        end_str = end_date.strftime("%b %d, %Y")
    else:
        start_str = end_str = "N/A"
        total_days_tracked = 0
        coverage_pct = 0

    # ── Summary stats ────────────────────────────────────────────────────────
    avg_steps = int(wellness["steps"].mean()) if not wellness.empty else 0
    avg_rhr = (
        round(wellness["resting_hr"].mean(), 1)
        if not wellness.empty
        and "resting_hr" in wellness.columns
        and not wellness["resting_hr"].isna().all()
        else None
    )
    avg_sleep = round(sleep["duration_hrs"].mean(), 1) if not sleep.empty else None
    total_activities = len(activities) if not activities.empty else 0
    total_cals = int(wellness["total_cals"].sum()) if not wellness.empty and "total_cals" in wellness.columns else 0

    # ── Build headline & subtext ─────────────────────────────────────────────
    greeting = f"Hey {user_name}!" if user_name else "Hey!"
    headline = (
        f"Your {target_year} in Health, Unwrapped."
        if target_year
        else "Your Health Data, Unwrapped."
    )

    stat_parts = [f"{avg_steps:,} avg daily steps"]
    if avg_rhr:
        stat_parts.append(f"{avg_rhr} bpm resting HR")
    if avg_sleep:
        stat_parts.append(f"{avg_sleep}h avg sleep")

    subtext = (
        f"{greeting} Here's your {target_year or 'all-time'} health data, "
        f"from {start_str} to {end_str}. "
        f"We tracked {total_days_tracked:,} days — about {coverage_pct}% of "
        f"{'that year' if target_year else 'the period'}. "
    )
    if total_activities > 0:
        subtext += f"You logged {total_activities:,} activities. "
    subtext += f"{' · '.join(stat_parts)}. "
    subtext += f"Here are the {content_slide_count} most interesting things about your health data."


    try:
        return Insight(
            id="intro",
            tier=0,
            card_type="intro",
            headline=headline,
            subtext=subtext,
            available=True,
            surprise_score=1.0,
            slide_number=1,
            narrative_phase="exposition",
            topic_tag="meta",
            emoji="👋",
            headline_stat={
                "metric": "days_tracked",
                "value": total_days_tracked,
                "unit": "days",
                "direction": "high",
            },
            context={
                "user_name": user_name,
                "start_date": start_str,
                "end_date": end_str,
                "days_tracked": total_days_tracked,
                "calendar_span": span_days,
                "coverage_pct": coverage_pct,
                "total_activities": total_activities,
                "avg_steps": avg_steps,
                "avg_rhr": avg_rhr,
                "avg_sleep": avg_sleep,
                "total_calories": total_cals,
            },
            language_constraints={
                "causal_language_prohibited": False,
                "suggested_framing": "welcome",
            },
        )
    except Exception as exc:
        print(f"[intro] build failed: {exc} — using minimal fallback")
        return Insight(
            id="intro", tier=0, card_type="intro",
            headline="Your Health, Unwrapped.",
            subtext="Your health story, told in data.",
            available=True, surprise_score=1.0,
            slide_number=1, narrative_phase="exposition",
        )


def _build_outro(data: dict, story: list[Insight]) -> Insight:
    wellness: pd.DataFrame = data.get("wellness", pd.DataFrame())
    avg_steps = round(wellness["steps"].mean(), 0) if not wellness.empty else 0

    return Insight(
        id="outro",
        tier=0,
        card_type="outro",
        headline="That was your year.",
        subtext=f"You averaged {avg_steps:,.0f} steps a day. Keep going.",
        available=True,
        surprise_score=0.0,
        topic_tag="meta",
        emoji="",
        headline_stat={
            "metric": "avg_daily_steps",
            "value": avg_steps,
            "unit": "steps",
            "direction": "high",
        },
        context={"avg_steps": avg_steps, "slide_count": len(story)},
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "closing",
        },
    )


# =============================================================================
# SUMMARY STATS
# =============================================================================


def _compute_summary(data: dict) -> dict:
    wellness: pd.DataFrame = data.get("wellness", pd.DataFrame())
    sleep: pd.DataFrame = data.get("sleep", pd.DataFrame())
    profile: pd.DataFrame = data.get("profile", pd.DataFrame())

    stats = {}
    if not wellness.empty:
        total_steps = int(wellness["steps"].sum()) if "steps" in wellness.columns else 0
        earth_pct = round(total_steps / 52_800_000 * 100, 4)
        stats.update(
            {
                "total_steps": total_steps,
                "earth_pct": earth_pct,
                "avg_daily_steps": (
                    round(wellness["steps"].mean(), 0)
                    if "steps" in wellness.columns
                    else 0
                ),
                "days_tracked": len(wellness),
            }
        )
        if "calories" in wellness.columns:
            stats["total_calories"] = int(wellness["calories"].sum())
        if "resting_hr" in wellness.columns:
            stats["avg_rhr"] = round(wellness["resting_hr"].mean(), 1)

    if not sleep.empty and "duration_hrs" in sleep.columns:
        stats["avg_sleep_hrs"] = round(sleep["duration_hrs"].mean(), 1)
        stats["nights_tracked"] = len(sleep)

    if not profile.empty:
        for col in ("display_name", "age", "gender"):
            if col in profile.columns:
                stats[col] = str(profile[col].iloc[0])

    return stats


# =============================================================================
# COMPUTE ALL INSIGHTS
# =============================================================================


def compute_all_insights(data: dict, residuals: dict) -> list[Insight]:
    wellness: pd.DataFrame = data.get("wellness", pd.DataFrame())
    sleep: pd.DataFrame = data.get("sleep", pd.DataFrame())
    activities: pd.DataFrame = data.get("activities", pd.DataFrame())
    profile: pd.DataFrame = data.get("profile", pd.DataFrame())

    all_insights: list[Insight] = []

    #  Tier 1 — Anomaly
    tier1_tasks = [
        (compute_peak_hr_context, (wellness, sleep, activities, residuals)),
        (compute_rhr_trend, (wellness, residuals)),
        (compute_best_streak, (wellness, residuals)),
        (compute_worst_sleep, (sleep, wellness, residuals)),
        (compute_sleep_step_correlation, (sleep, wellness, residuals)),
        (compute_activity_trend, (wellness, residuals)),
        (compute_best_step_day, (wellness, residuals)),
    ]

    #  Tier 1 — Seasonality (from Prophet s(t) components)
    tier1_seasonality_tasks = [
        (compute_best_day_of_week, (wellness, residuals)),
        (compute_seasonal_rhythm, (wellness, residuals)),
        (compute_sleep_day_pattern, (sleep, residuals)),
    ]
    tier1_tasks.extend(tier1_seasonality_tasks)

    for fn, args in tier1_tasks:
        try:
            insight = fn(*args)
            if insight.available:
                all_insights.append(insight)
                print(f"  [T1 OK] {insight.id}  score={insight.surprise_score:.3f}")
            else:
                print(f"  [T1 SKIP] {insight.id}: {insight.subtext[:60]}")
        except Exception as exc:
            print(f"  [T1 ERR] {fn.__name__}: {exc}")
            traceback.print_exc()

    #  Tier 2 — Personality
    tier2_tasks = [
        (classify_activity_type, (wellness,)),
        (classify_sleep_type, (sleep,)),
        (classify_heart_type, (wellness, profile)),
        (classify_consistency_type, (wellness,)),
    ]

    for fn, args in tier2_tasks:
        try:
            insight = fn(*args)
            if insight.available:
                all_insights.append(insight)
                print(
                    f"  [T2 OK] {insight.id}  score={insight.surprise_score:.3f}  archetype={getattr(insight,'archetype','')}"
                )
            else:
                print(f"  [T2 SKIP] {insight.id}: {insight.subtext[:60]}")
        except Exception as exc:
            print(f"  [T2 ERR] {fn.__name__}: {exc}")
            traceback.print_exc()

    #  Tier 3 — Context
    tier3_tasks = [
        (compute_steps_landmark, (wellness,)),
        (compute_sleep_vs_recommended, (sleep,)),
        (compute_rhr_vs_population, (wellness, profile)),
        (compute_calorie_summary, (wellness,)),
        (compute_vo2max_trend, (wellness,)),
        (compute_best_activity, (activities,)),
        (compute_activity_type_breakdown, (activities,)),
    ]

    for fn, args in tier3_tasks:
        try:
            insight = fn(*args)
            if insight.available:
                all_insights.append(insight)
                print(f"  [T3 OK] {insight.id}  score={insight.surprise_score:.3f}")
            else:
                print(f"  [T3 SKIP] {insight.id}: {insight.subtext[:60]}")
        except Exception as exc:
            print(f"  [T3 ERR] {fn.__name__}: {exc}")
            traceback.print_exc()

    #  Tier 4 — Predictive
    tier4_tasks = [
        (compute_sleep_step_prediction, (sleep, wellness)),
        (compute_best_month_pattern, (wellness, sleep)),
    ]

    for fn, args in tier4_tasks:
        try:
            insight = fn(*args)
            if insight.available:
                all_insights.append(insight)
                print(f"  [T4 OK] {insight.id}  score={insight.surprise_score:.3f}")
            else:
                print(f"  [T4 SKIP] {insight.id}: {insight.subtext[:60]}")
        except Exception as exc:
            print(f"  [T4 ERR] {fn.__name__}: {exc}")
            traceback.print_exc()

    return all_insights


# =============================================================================
# SERIALISE SLIDE TO DICT
# =============================================================================


def _slide_to_dict(slide: Insight, llm_copy: dict) -> dict:
    """Convert Insight → JSON-serialisable dict for wrapped.json."""
    num = slide.slide_number
    copy = llm_copy.get(num, {})

    result: dict = {
        "slide_number": num,
        "narrative_phase": slide.narrative_phase,
        "id": slide.id,
        "tier": slide.tier,
        "type": slide.card_type,
        "emoji": slide.emoji,
        # Display copy (LLM-generated or fallback template)
        "title": copy.get("headline", slide.headline),
        "body": copy.get("body", slide.subtext),
        # Data for rendering charts
        "data": slide.data,
        # Scoring transparency
        "surprise_score": round(slide.surprise_score, 4),
        "score_components": {
            "magnitude": round(slide.magnitude, 4),
            "reliability": round(slide.reliability, 4),
            "personal_delta": round(slide.personal_delta, 4),
            "population_delta": round(slide.population_delta, 4),
        },
    }

    # Personality extras
    if isinstance(slide, PersonalityInsight):
        result.update(
            {
                "archetype": slide.archetype,
                "archetype_color": slide.archetype_color,
                "archetype_icon": slide.archetype_icon,
            }
        )

    return result


# =============================================================================
# YEAR COVERAGE UTILITY
# =============================================================================


def get_year_coverage(db_path: str = DB_PATH) -> list[dict]:
    """Return per-year coverage stats for the year-picker UI.

    Each dict:
      {'year': int, 'days': int, 'coverage_pct': float,
       'avg_steps': int, 'avg_rhr': float | None, 'avg_sleep': float | None}
    """
    from src.ingestion.load_data import load_all  # noqa: already imported above

    data = load_all(db_path)
    wellness: pd.DataFrame = data.get("wellness", pd.DataFrame())
    sleep: pd.DataFrame = data.get("sleep", pd.DataFrame())

    if wellness.empty:
        return []

    results = []
    for year in sorted(wellness["year"].dropna().unique(), reverse=True):
        year = int(year)
        wyr = wellness[wellness["year"] == year]
        # Calendar span within that year (Jan1 to Dec31 or last date)
        span_days = 366 if year % 4 == 0 else 365
        coverage_pct = round(len(wyr) / span_days * 100, 1)

        syr = sleep[sleep["year"] == year] if not sleep.empty else pd.DataFrame()

        results.append(
            {
                "year": year,
                "days": len(wyr),
                "coverage_pct": coverage_pct,
                "avg_steps": int(wyr["steps"].mean()) if len(wyr) > 0 else 0,
                "avg_rhr": (
                    round(wyr["resting_hr"].mean(), 1)
                    if "resting_hr" in wyr.columns and not wyr["resting_hr"].isna().all()
                    else None
                ),
                "avg_sleep": (
                    round(syr["duration_hrs"].mean(), 1)
                    if not syr.empty
                    else None
                ),
            }
        )
    return results


# =============================================================================
# MAIN PIPELINE
# =============================================================================


def generate_wrapped(
    db_path: str = DB_PATH,
    output_path: str = OUTPUT_PATH,
    target_year: int | None = None,
) -> dict:
    print("\n" + "=" * 60)
    print("  GARMIN INSIGHT ENGINE")
    print("=" * 60)

    #  1. LOAD DATA
    print("\n[1/7] Loading data…")
    data_full = load_all(db_path)
    wellness_full = data_full.get("wellness", pd.DataFrame())
    sleep_full = data_full.get("sleep", pd.DataFrame())
    activities_full = data_full.get("activities", pd.DataFrame())
    print(f"  Full history — Wellness rows: {len(wellness_full)}  Sleep rows: {len(sleep_full)}")

    # Filter to target year if specified; keep full data for baselines
    if target_year is not None:
        wellness = wellness_full[wellness_full["year"] == target_year].copy() if "year" in wellness_full.columns else wellness_full
        sleep = sleep_full[sleep_full["year"] == target_year].copy() if not sleep_full.empty and "year" in sleep_full.columns else sleep_full
        activities = activities_full[activities_full["year"] == target_year].copy() if not activities_full.empty and "year" in activities_full.columns else activities_full
        print(f"  Year {target_year} — Wellness: {len(wellness)}  Sleep: {len(sleep)}  Activities: {len(activities)}")
    else:
        wellness, sleep, activities = wellness_full, sleep_full, activities_full

    data = {**data_full, "wellness": wellness, "sleep": sleep, "activities": activities}
    data["wellness_full"] = wellness_full  # baselines use full history
    data["sleep_full"] = sleep_full
    data["target_year"] = target_year

    #  2. DECOMPOSE — run on the filtered year (captures that year's seasonal pattern)
    print("\n[2/7] Running Prophet decomposition…")
    try:
        residuals = run_decomposition(wellness, sleep)
        print(f"  Decomposed metrics: {list(residuals.keys())}")
    except Exception as exc:
        print(f"  [WARN] Decomposition failed: {exc} — continuing without residuals")
        residuals = {}

    #  3. COMPUTE ALL INSIGHTS
    print("\n[3/7] Computing insights…")
    all_insights = compute_all_insights(data, residuals)
    print(f"  Available insights: {len(all_insights)}")

    if not all_insights:
        print("  [ERROR] No insights available — check data quality.")
        return {}

    #  4. RANK WITH MMR
    print("\n[4/7] Ranking with MMR…")
    selected = select_slides(all_insights)
    print(f"  Selected {len(selected)} content slides")

    #  5. BUILD STRUCTURAL CARDS
    intro = _build_intro(data, content_slide_count=len(selected))
    outro = _build_outro(data, selected)

    #  6. ORDER (FREYTAG ARC)
    print("\n[5/7] Ordering Freytag narrative arc…")
    ordered_slides = order_insights(selected, intro, outro)
    print(f"  Final slide count: {len(ordered_slides)}")
    for s in ordered_slides:
        print(
            f"    Slide {s.slide_number:2d} [{s.narrative_phase:14s}]  {s.id}  (T{s.tier})"
        )

    #  7. LLM GENERATION
    print("\n[6/7] Generating narrative copy…")
    user_summary = _compute_summary(data)
    llm_copy = generate_slides_llm(ordered_slides, user_summary)

    #  8. ASSEMBLE OUTPUT JSON
    print("\n[7/7] Writing wrapped.json…")
    slides_json = [_slide_to_dict(s, llm_copy) for s in ordered_slides]

    final_output = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "user_summary": user_summary,
        "available_insights_count": len(all_insights),
        "content_slide_count": len(selected),
        "slides": slides_json,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, default=str)

    print(f"\n[OK] Done!  {len(slides_json)} slides written -> {out_path}")
    print("=" * 60)

    return final_output


if __name__ == "__main__":
    generate_wrapped()
