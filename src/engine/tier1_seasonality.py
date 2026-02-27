"""
Tier 1 — Seasonality Insights.

Extracts insights from Prophet's seasonal components g(t), s(t):
  - Best / worst day of week from the weekly seasonality curve
  - Seasonal amplitude (how much your routine varies by day)
  - Best / worst season from the yearly seasonality curve
"""

from __future__ import annotations

import pandas as pd

from .insight import Insight
from .scoring import compute_surprise, magnitude_raw, reliability_count, personal_delta as pd_score

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# =============================================================================
# 1. BEST DAY OF WEEK — from s(t) weekly component
# =============================================================================


def compute_best_day_of_week(
    wellness: pd.DataFrame,
    residuals: dict | None = None,
) -> Insight:
    """Which day of the week do you consistently move the most?

    Uses Prophet weekly seasonality when available, otherwise falls back
    to raw day-of-week means.
    """
    if wellness.empty or len(wellness) < 28:
        return _unavailable("best_day_of_week", "Need 4+ weeks of data")

    # Try Prophet weekly seasonality first
    steps_decomp = residuals.get("steps") if residuals else None

    if steps_decomp is not None and "weekly" in steps_decomp.columns and not steps_decomp.empty:
        df = steps_decomp.copy()
        df["dow_num"] = pd.to_datetime(df["date"]).dt.dayofweek
        dow_effect = df.groupby("dow_num")["weekly"].mean()
    else:
        # Fallback: compute raw day-of-week deviation from overall mean
        overall_mean = wellness["steps"].mean()
        dow_means = wellness.groupby("dow_num")["steps"].mean()
        dow_effect = dow_means - overall_mean

    if dow_effect.empty:
        return _unavailable("best_day_of_week", "Cannot compute day-of-week pattern")

    best_dow = int(dow_effect.idxmax())
    worst_dow = int(dow_effect.idxmin())
    best_name = DAY_NAMES[best_dow]
    worst_name = DAY_NAMES[worst_dow]

    # Compute the ratio: best day avg vs overall avg
    overall_mean = wellness["steps"].mean()
    best_day_mean = wellness[wellness["dow_num"] == best_dow]["steps"].mean()
    worst_day_mean = wellness[wellness["dow_num"] == worst_dow]["steps"].mean()

    if overall_mean <= 0:
        return _unavailable("best_day_of_week", "No valid step data")

    best_ratio = best_day_mean / overall_mean
    worst_ratio = worst_day_mean / overall_mean

    # Amplitude: spread between best and worst day
    amplitude = (best_day_mean - worst_day_mean) / overall_mean

    if amplitude < 0.15:
        return _unavailable("best_day_of_week", "Day-of-week variation too small to be interesting")

    # Build all 7 days for chart
    chart_data = []
    for dow in range(7):
        day_mean = wellness[wellness["dow_num"] == dow]["steps"].mean()
        chart_data.append({"day": DAY_NAMES[dow], "avg_steps": round(day_mean, 0)})

    M = magnitude_raw(amplitude, 1.5)  # 150% spread = saturates
    R = reliability_count(len(wellness), 28)
    D_p = pd_score(best_day_mean, wellness["steps"])
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="best_day_of_week",
        tier=1,
        card_type="stat_with_chart",
        headline=f"{best_name}s are your power day",
        subtext=(
            f"You average {best_day_mean:,.0f} steps on {best_name}s — "
            f"{best_ratio:.1f}× your daily average. "
            f"{worst_name}s? Just {worst_day_mean:,.0f}. "
            f"Your week has a {amplitude:.0%} swing from low to high."
        ),
        data={
            "best_day": best_name,
            "best_avg": round(best_day_mean, 0),
            "worst_day": worst_name,
            "worst_avg": round(worst_day_mean, 0),
            "overall_avg": round(overall_mean, 0),
            "best_ratio": round(best_ratio, 2),
            "amplitude": round(amplitude, 3),
            "chart_type": "bar",
            "chart_labels": [d["day"][:3] for d in chart_data],
            "chart_values": [d["avg_steps"] for d in chart_data],
            "chart_label": "Avg Steps by Day of Week",
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="steps",
        emoji="📅",
        headline_stat={
            "metric": "best_day_ratio",
            "value": round(best_ratio, 2),
            "unit": "×",
            "direction": "high",
        },
        context={
            "best_day": best_name,
            "worst_day": worst_name,
            "amplitude": round(amplitude, 3),
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "discovery",
        },
    )


# =============================================================================
# 2. SEASONAL RHYTHM — from s(t) yearly component
# =============================================================================


def compute_seasonal_rhythm(
    wellness: pd.DataFrame,
    residuals: dict | None = None,
) -> Insight:
    """Which season are you most/least active in?

    Uses Prophet yearly seasonality when available, otherwise raw monthly means.
    """
    if wellness.empty or len(wellness) < 90:
        return _unavailable("seasonal_rhythm", "Need 3+ months of data")

    SEASONS = {
        "Winter": [12, 1, 2],
        "Spring": [3, 4, 5],
        "Summer": [6, 7, 8],
        "Fall": [9, 10, 11],
    }

    # Try Prophet yearly seasonality
    steps_decomp = residuals.get("steps") if residuals else None

    if steps_decomp is not None and "yearly" in steps_decomp.columns and not steps_decomp.empty:
        df = steps_decomp.copy()
        df["month"] = pd.to_datetime(df["date"]).dt.month
        season_effect = {}
        for season, months in SEASONS.items():
            mask = df["month"].isin(months)
            if mask.any():
                season_effect[season] = df.loc[mask, "yearly"].mean()
    else:
        # Fallback: raw monthly deviation
        overall_mean = wellness["steps"].mean()
        season_effect = {}
        for season, months in SEASONS.items():
            mask = wellness["month"].isin(months)
            if mask.any():
                season_effect[season] = wellness.loc[mask, "steps"].mean() - overall_mean

    if len(season_effect) < 2:
        return _unavailable("seasonal_rhythm", "Not enough seasonal coverage")

    best_season = max(season_effect, key=season_effect.get)
    worst_season = min(season_effect, key=season_effect.get)

    overall_mean = wellness["steps"].mean()
    best_mean = wellness[wellness["month"].isin(SEASONS[best_season])]["steps"].mean()
    worst_mean = wellness[wellness["month"].isin(SEASONS[worst_season])]["steps"].mean()

    if overall_mean <= 0:
        return _unavailable("seasonal_rhythm", "No valid step data")

    spread = (best_mean - worst_mean) / overall_mean
    if spread < 0.10:
        return _unavailable("seasonal_rhythm", "Seasonal variation too small")

    # Monthly chart
    monthly = wellness.groupby("month")["steps"].mean().reset_index()
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    M = magnitude_raw(spread, 1.0)
    R = reliability_count(len(wellness), 90)
    D_p = pd_score(best_mean, wellness["steps"])
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    season_emoji = {"Winter": "❄️", "Spring": "🌱", "Summer": "☀️", "Fall": "🍂"}

    return Insight(
        id="seasonal_rhythm",
        tier=1,
        card_type="stat_with_chart",
        headline=f"{best_season} is your season",
        subtext=(
            f"You're {spread:.0%} more active in {best_season} than {worst_season}. "
            f"{best_season} avg: {best_mean:,.0f} steps/day. "
            f"{worst_season}: {worst_mean:,.0f}."
        ),
        data={
            "best_season": best_season,
            "worst_season": worst_season,
            "best_avg": round(best_mean, 0),
            "worst_avg": round(worst_mean, 0),
            "spread": round(spread, 3),
            "chart_type": "bar",
            "chart_labels": month_labels[:len(monthly)],
            "chart_values": monthly["steps"].round(0).tolist(),
            "chart_label": "Monthly Avg Steps",
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="steps",
        emoji=season_emoji.get(best_season, "🌍"),
        headline_stat={
            "metric": "seasonal_spread",
            "value": round(spread, 3),
            "unit": "ratio",
            "direction": "high",
        },
        context={
            "best_season": best_season,
            "worst_season": worst_season,
            "spread": round(spread, 3),
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "discovery",
        },
    )


# =============================================================================
# 3. SLEEP DAY-OF-WEEK PATTERN — from sleep weekly seasonality
# =============================================================================


def compute_sleep_day_pattern(
    sleep: pd.DataFrame,
    residuals: dict | None = None,
) -> Insight:
    """Which night of the week do you sleep best/worst?"""
    if sleep.empty or len(sleep) < 28:
        return _unavailable("sleep_day_pattern", "Need 4+ weeks of sleep data")

    # Try Prophet weekly seasonality for sleep
    sleep_decomp = residuals.get("sleep") if residuals else None

    if sleep_decomp is not None and "weekly" in sleep_decomp.columns and not sleep_decomp.empty:
        df = sleep_decomp.copy()
        df["dow_num"] = pd.to_datetime(df["date"]).dt.dayofweek
        dow_effect = df.groupby("dow_num")["weekly"].mean()
    else:
        overall_mean = sleep["duration_hrs"].mean()
        dow_means = sleep.groupby("dow_num")["duration_hrs"].mean()
        dow_effect = dow_means - overall_mean

    if dow_effect.empty:
        return _unavailable("sleep_day_pattern", "Cannot compute sleep day pattern")

    best_dow = int(dow_effect.idxmax())
    worst_dow = int(dow_effect.idxmin())
    best_name = DAY_NAMES[best_dow]
    worst_name = DAY_NAMES[worst_dow]

    best_hrs = sleep[sleep["dow_num"] == best_dow]["duration_hrs"].mean()
    worst_hrs = sleep[sleep["dow_num"] == worst_dow]["duration_hrs"].mean()
    overall_avg = sleep["duration_hrs"].mean()
    diff_hrs = best_hrs - worst_hrs

    if diff_hrs < 0.3:
        return _unavailable("sleep_day_pattern", "Sleep variation by day too small")

    chart_data = []
    for dow in range(7):
        day_mean = sleep[sleep["dow_num"] == dow]["duration_hrs"].mean()
        chart_data.append({"day": DAY_NAMES[dow], "avg_hrs": round(day_mean, 1)})

    M = magnitude_raw(diff_hrs, 3.0)
    R = reliability_count(len(sleep), 28)
    D_p = pd_score(best_hrs, sleep["duration_hrs"])
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="sleep_day_pattern",
        tier=1,
        card_type="stat_with_chart",
        headline=f"Best sleep: {best_name} nights",
        subtext=(
            f"You sleep {best_hrs:.1f}h on {best_name} nights vs {worst_hrs:.1f}h on {worst_name}s. "
            f"That's a {diff_hrs:.1f}h swing in your weekly sleep rhythm."
        ),
        data={
            "best_night": best_name,
            "worst_night": worst_name,
            "best_hrs": round(best_hrs, 1),
            "worst_hrs": round(worst_hrs, 1),
            "diff_hrs": round(diff_hrs, 1),
            "chart_type": "bar",
            "chart_labels": [d["day"][:3] for d in chart_data],
            "chart_values": [d["avg_hrs"] for d in chart_data],
            "chart_label": "Avg Sleep by Night (hrs)",
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="sleep",
        emoji="🌙",
        headline_stat={
            "metric": "sleep_day_swing",
            "value": round(diff_hrs, 1),
            "unit": "hrs",
            "direction": "high",
        },
        context={
            "best_night": best_name,
            "worst_night": worst_name,
            "diff_hrs": round(diff_hrs, 1),
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "discovery",
        },
    )


# =============================================================================
# HELPER
# =============================================================================


def _unavailable(insight_id: str, reason: str) -> Insight:
    return Insight(
        id=insight_id,
        tier=1,
        card_type="stat",
        headline="",
        subtext=reason,
        available=False,
        surprise_score=0.0,
    )
