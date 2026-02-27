"""
Tier 2: Personality Classification
Give the user a memorable archetype based on their actual data patterns.
These are the slides people screenshot and share.

Now populates:
  - archetype_ratio, archetype_boundary (for LLM payload context)
  - headline_stat, context, language_constraints dicts
  - Proper four-component surprise score via scoring.py
"""

from __future__ import annotations

import pandas as pd

from .insight import Insight, PersonalityInsight
from .norms import RHR_NORMS
from .scoring import (
    compute_surprise,
    magnitude_raw,
    reliability_count,
    personal_delta as pd_score,
)

# =============================================================================
# 1. ACTIVITY PERSONALITY
# =============================================================================


def classify_activity_type(wellness: pd.DataFrame) -> Insight:
    """Classify activity pattern based on weekday vs weekend steps and variance."""

    if len(wellness) < 30:
        return _unavailable("activity_personality")

    weekday_steps = wellness[wellness["is_weekend"] == False]["steps"].mean()
    weekend_steps = wellness[wellness["is_weekend"] == True]["steps"].mean()

    monthly_avg = wellness.groupby(["year", "month"])["steps"].mean()
    cv = monthly_avg.std() / monthly_avg.mean() if monthly_avg.mean() > 0 else 0

    ratio = weekend_steps / weekday_steps if weekday_steps > 0 else 1

    # Classify
    if ratio > 1.5 and cv < 0.35:
        archetype = "Weekend Warrior"
        desc = f"Weekdays: {weekday_steps:,.0f} steps. Weekends: {weekend_steps:,.0f}. You save your energy all week and unleash it when it counts."
        color = "#ff6b35"
        icon = ""
        boundary = 1.5
        ratio_val = round(ratio, 2)
    elif cv > 0.4:
        archetype = "The Wildcard"
        desc = "Some months you're unstoppable, others barely there. High variance is your signature — you move in bursts."
        color = "#a855f7"
        icon = ""
        boundary = 0.4
        ratio_val = round(cv, 2)
    elif ratio < 0.7:
        archetype = "9-to-5 Mover"
        desc = f"You're actually more active on weekdays ({weekday_steps:,.0f} avg) than weekends ({weekend_steps:,.0f}). Work keeps you moving."
        color = "#3b82f6"
        icon = ""
        boundary = 0.7
        ratio_val = round(ratio, 2)
    else:
        archetype = "Steady Pacer"
        desc = f"Consistent {wellness['steps'].mean():,.0f} steps day after day. No dramatic peaks, no crashes. You're the tortoise — and the tortoise wins."
        color = "#00d4aa"
        icon = ""
        boundary = 0.25
        ratio_val = round(cv, 2)

    M = magnitude_raw(abs(ratio - 1.0) + cv, 1.5)
    R = reliability_count(len(wellness), 30)
    D_p = pd_score(weekend_steps, wellness["steps"])
    D_pop = 0.5  # personality doesn't have a population comparison

    score = compute_surprise(M, R, D_p, D_pop)

    return PersonalityInsight(
        id="activity_personality",
        tier=2,
        card_type="personality",
        headline=archetype,
        subtext=desc,
        data={
            "weekday_avg": round(weekday_steps, 0),
            "weekend_avg": round(weekend_steps, 0),
            "ratio": round(ratio, 2),
            "cv": round(cv, 2),
            "archetype": archetype,
            "color": color,
            "icon": icon,
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="personality_activity",
        archetype=archetype,
        archetype_color=color,
        archetype_icon=icon,
        archetype_ratio=ratio_val,
        archetype_boundary=boundary,
        emoji=icon,
        headline_stat={
            "metric": "weekend_vs_weekday_step_ratio",
            "value": round(ratio, 2),
            "unit": "ratio",
            "direction": "high",
        },
        context={
            "archetype_label": archetype,
            "weekday_mean_steps": round(weekday_steps, 0),
            "weekend_mean_steps": round(weekend_steps, 0),
            "archetype_boundary_ratio": boundary,
            "archetype_ratio": ratio_val,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "identity",
        },
    )


# =============================================================================
# 2. SLEEP PERSONALITY
# =============================================================================


def classify_sleep_type(sleep: pd.DataFrame) -> Insight:
    """Classify sleep pattern based on bedtime and consistency."""

    if len(sleep) < 20:
        return _unavailable("sleep_personality")

    valid = sleep[sleep["bedtime_hour"].notna()].copy()
    if len(valid) < 20:
        return _unavailable("sleep_personality")

    median_bedtime = valid["bedtime_hour"].median()
    bedtime_std = valid["bedtime_hour"].std()
    avg_duration = valid["duration_hrs"].mean()

    def is_late(hour):
        return hour >= 23 or hour <= 4

    late_nights_pct = valid["bedtime_hour"].apply(is_late).mean()

    if bedtime_std > 2.5:
        archetype = "Chaotic Sleeper"
        desc = f"Your bedtime varies wildly. Your body craves more rhythm. Avg {avg_duration:.1f}h/night."
        color = "#ef4444"
        icon = ""
        boundary = 2.5
        ratio_val = round(bedtime_std, 1)
    elif late_nights_pct > 0.5:
        archetype = "Night Owl"
        h12 = int(median_bedtime) if median_bedtime < 12 else int(median_bedtime) - 12
        ampm = "AM" if median_bedtime < 12 else "PM"
        desc = f"You typically sleep around {h12 or 12}{ampm}. The night is yours — but so is the sleep debt."
        color = "#6366f1"
        icon = ""
        boundary = 0.5
        ratio_val = round(late_nights_pct, 2)
    elif median_bedtime < 22:
        archetype = "Early Riser"
        h12 = int(median_bedtime) if median_bedtime < 12 else int(median_bedtime) - 12
        desc = f"Lights out around {h12 or 12}PM. You're disciplined with sleep — and likely the first one up."
        color = "#f59e0b"
        icon = ""
        boundary = 22.0
        ratio_val = round(median_bedtime, 1)
    else:
        archetype = "Consistent Dreamer"
        desc = f"Regular schedule, solid {avg_duration:.1f}h average. You've got sleep figured out."
        color = "#00d4aa"
        icon = ""
        boundary = 2.5
        ratio_val = round(bedtime_std, 1)

    M = magnitude_raw(late_nights_pct + bedtime_std / 5, 1.0)
    R = reliability_count(len(valid), 20)
    D_p = pd_score(avg_duration, valid["duration_hrs"])
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    return PersonalityInsight(
        id="sleep_personality",
        tier=2,
        card_type="personality",
        headline=archetype,
        subtext=desc,
        data={
            "median_bedtime": round(median_bedtime, 1),
            "bedtime_std": round(bedtime_std, 1),
            "avg_duration": round(avg_duration, 1),
            "late_nights_pct": round(late_nights_pct * 100, 1),
            "archetype": archetype,
            "color": color,
            "icon": icon,
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="personality_sleep",
        archetype=archetype,
        archetype_color=color,
        archetype_icon=icon,
        archetype_ratio=ratio_val,
        archetype_boundary=boundary,
        emoji=icon,
        headline_stat={
            "metric": "median_bedtime_hour",
            "value": round(median_bedtime, 1),
            "unit": "hour",
            "direction": "high" if late_nights_pct > 0.5 else "stable",
        },
        context={
            "archetype_label": archetype,
            "median_bedtime": round(median_bedtime, 1),
            "bedtime_std": round(bedtime_std, 1),
            "avg_duration": round(avg_duration, 1),
            "archetype_ratio": ratio_val,
            "archetype_boundary": boundary,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "identity",
        },
    )


# =============================================================================
# 3. HEART TYPE
# =============================================================================


def classify_heart_type(wellness: pd.DataFrame, profile: pd.DataFrame) -> Insight:
    """Classify cardiovascular fitness based on resting HR."""

    rhr_data = wellness[wellness["resting_hr"].notna()]
    if len(rhr_data) < 14:
        return _unavailable("heart_personality")

    avg_rhr = rhr_data["resting_hr"].mean()
    age_band = profile["age_band"].iloc[0] if "age_band" in profile.columns else "26-35"
    gender = profile["gender"].iloc[0] if not profile.empty else "MALE"

    norm = RHR_NORMS.get(age_band, {}).get(
        gender, {"avg": 72, "std": 10, "fit_threshold": 62, "athlete_threshold": 52}
    )
    pop_avg = norm["avg"]
    fit_thr = norm["fit_threshold"]
    ath_thr = norm["athlete_threshold"]
    delta = avg_rhr - pop_avg

    if avg_rhr <= ath_thr:
        archetype = "Cardiac Athlete"
        desc = f"Resting HR of {avg_rhr:.0f} bpm — elite territory. Your heart pumps more blood per beat than most."
        color = "#00d4aa"
        icon = ""
        boundary = ath_thr
    elif avg_rhr <= fit_thr:
        archetype = "Cool Engine"
        desc = f"Your resting HR of {avg_rhr:.0f} bpm is {abs(delta):.0f} below average for your age. Genuinely impressive cardio fitness."
        color = "#3b82f6"
        icon = ""
        boundary = fit_thr
    elif avg_rhr <= pop_avg + 5:
        archetype = "Average Ticker"
        desc = f"Resting HR of {avg_rhr:.0f} bpm — right around average ({pop_avg} for your age). Solid baseline, room to grow."
        color = "#f59e0b"
        icon = ""
        boundary = pop_avg + 5
    else:
        archetype = "High Revver"
        desc = f"Resting HR of {avg_rhr:.0f} bpm — {delta:.0f} above average. Stress, caffeine, and less cardio can all push this up."
        color = "#ef4444"
        icon = ""
        boundary = pop_avg + 5

    M = magnitude_raw(abs(delta), 15.0)
    R = reliability_count(len(rhr_data), 60)
    D_p = pd_score(avg_rhr, rhr_data["resting_hr"])
    D_pop = magnitude_raw(abs(delta), norm.get("std", 10) * 3)

    score = compute_surprise(M, R, D_p, D_pop)

    return PersonalityInsight(
        id="heart_personality",
        tier=2,
        card_type="personality",
        headline=archetype,
        subtext=desc,
        data={
            "avg_rhr": round(avg_rhr, 1),
            "pop_avg": pop_avg,
            "delta": round(delta, 1),
            "fit_threshold": fit_thr,
            "athlete_threshold": ath_thr,
            "archetype": archetype,
            "color": color,
            "icon": icon,
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="personality_hr",
        archetype=archetype,
        archetype_color=color,
        archetype_icon=icon,
        archetype_ratio=round(avg_rhr, 1),
        archetype_boundary=boundary,
        emoji=icon,
        headline_stat={
            "metric": "avg_rhr_bpm",
            "value": round(avg_rhr, 1),
            "unit": "bpm",
            "direction": "low",
        },
        context={
            "archetype_label": archetype,
            "avg_rhr": round(avg_rhr, 1),
            "pop_avg": pop_avg,
            "delta": round(delta, 1),
            "fit_threshold": fit_thr,
            "athlete_threshold": ath_thr,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "identity",
        },
    )


# =============================================================================
# 4. CONSISTENCY TYPE
# =============================================================================


def classify_consistency_type(wellness: pd.DataFrame) -> Insight:
    """Classify based on day-to-day step variance."""

    if len(wellness) < 30:
        return _unavailable("consistency_personality")

    steps = wellness["steps"].dropna()
    cv = steps.std() / steps.mean() if steps.mean() > 0 else 0

    monthly_avg = wellness.groupby("month")["steps"].mean()
    seasonal_amplitude = (
        (monthly_avg.max() - monthly_avg.min()) / monthly_avg.mean()
        if monthly_avg.mean() > 0
        else 0
    )

    if cv < 0.4 and seasonal_amplitude < 0.3:
        archetype = "The Machine"
        desc = f"You average {steps.mean():,.0f} steps with almost no variation (CV: {cv:.2f}). You show up every single day."
        color = "#00d4aa"
        icon = ""
        boundary = 0.4
        ratio_val = round(cv, 3)
    elif seasonal_amplitude > 0.5:
        month_names = {
            1: "Jan",
            2: "Feb",
            3: "Mar",
            4: "Apr",
            5: "May",
            6: "Jun",
            7: "Jul",
            8: "Aug",
            9: "Sep",
            10: "Oct",
            11: "Nov",
            12: "Dec",
        }
        peak_m = monthly_avg.idxmax()
        low_m = monthly_avg.idxmin()
        archetype = "Seasonal Athlete"
        desc = f"Peak in {month_names.get(peak_m,'?')}, low in {month_names.get(low_m,'?')}. You're driven by the seasons."
        color = "#f59e0b"
        icon = ""
        boundary = 0.5
        ratio_val = round(seasonal_amplitude, 3)
    else:
        archetype = "Free Spirit"
        desc = f"High day-to-day variance (CV: {cv:.2f}) but no clear pattern. You move when you feel like it."
        color = "#a855f7"
        icon = ""
        boundary = 0.4
        ratio_val = round(cv, 3)

    M = magnitude_raw(cv + seasonal_amplitude / 2, 1.0)
    R = reliability_count(len(wellness), 30)
    D_p = pd_score(cv, pd.Series([0.3, 0.4, 0.5]))
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    return PersonalityInsight(
        id="consistency_personality",
        tier=2,
        card_type="personality",
        headline=archetype,
        subtext=desc,
        data={
            "cv": round(cv, 3),
            "seasonal_amplitude": round(seasonal_amplitude, 3),
            "avg_steps": round(steps.mean(), 0),
            "std_steps": round(steps.std(), 0),
            "archetype": archetype,
            "color": color,
            "icon": icon,
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="personality_consistency",
        archetype=archetype,
        archetype_color=color,
        archetype_icon=icon,
        archetype_ratio=ratio_val,
        archetype_boundary=boundary,
        emoji=icon,
        headline_stat={
            "metric": "step_cv",
            "value": round(cv, 3),
            "unit": "CV",
            "direction": "low",
        },
        context={
            "archetype_label": archetype,
            "cv": round(cv, 3),
            "seasonal_amplitude": round(seasonal_amplitude, 3),
            "avg_steps": round(steps.mean(), 0),
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "identity",
        },
    )


# =============================================================================
# HELPER
# =============================================================================


def _unavailable(insight_id: str) -> Insight:
    return Insight(
        id=insight_id,
        tier=2,
        card_type="personality",
        headline="",
        subtext="Not enough data",
        available=False,
        surprise_score=0.0,
    )
