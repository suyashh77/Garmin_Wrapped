"""
Tier 1: Anomaly Detection
Runs on Prophet residuals when available (decompose.py).
Falls back to raw z-scores on the source DataFrame when residuals are absent.
"""

from __future__ import annotations

import pandas as pd
from typing import Optional

from .insight import Insight
from .scoring import (
    compute_surprise,
    magnitude_raw,
    reliability_z,
    reliability_count,
    reliability_correlation,
    personal_delta as pd_score,
)
from .stats_utils import linregress, pearsonr
from .config import Z_MAX_SCORE, MIN_STREAK_DAYS

# =============================================================================
# 1. PEAK HR CONTEXT
# =============================================================================


def compute_peak_hr_context(
    wellness: pd.DataFrame,
    sleep: pd.DataFrame,
    activities: pd.DataFrame,
    residuals: Optional[dict] = None,
) -> Insight:
    """Find max HR day and add context about what preceded it."""

    if wellness.empty or wellness["max_hr"].isna().all():
        return _unavailable("peak_hr_context", "Not enough HR data")

    if not activities.empty and "max_hr" in activities.columns:
        valid_acts = activities[activities["max_hr"] > 100].copy()
        if not valid_acts.empty:
            peak_row = valid_acts.loc[valid_acts["max_hr"].idxmax()]
            peak_hr = int(peak_row["max_hr"])
            peak_date = pd.to_datetime(peak_row["date"])
            activity_type = (
                str(peak_row.get("activity_type", "workout")).replace("_", " ").title()
            )
        else:
            peak_row = wellness.loc[wellness["max_hr"].idxmax()]
            peak_hr = int(peak_row["max_hr"])
            peak_date = peak_row["date"]
            activity_type = "workout"
    else:
        peak_row = wellness.loc[wellness["max_hr"].idxmax()]
        peak_hr = int(peak_row["max_hr"])
        peak_date = peak_row["date"]
        activity_type = "workout"

    # Sleep the night before
    sleep_before = None
    if not sleep.empty:
        night_before = peak_date - pd.Timedelta(days=1)
        sleep_match = sleep[sleep["date"].dt.date == night_before.date()]
        if not sleep_match.empty:
            sleep_before = round(sleep_match["duration_hrs"].iloc[0], 1)

    typical_max = wellness["max_hr"].quantile(0.75)
    unusualness = (peak_hr - typical_max) / max(typical_max, 1)

    M = magnitude_raw(abs(unusualness), 0.3)  # 30% above typical = saturates
    R = reliability_z(unusualness * 4, Z_MAX_SCORE)  # proxy reliability
    D_p = pd_score(peak_hr, wellness["max_hr"].dropna())
    D_pop = 0.5  # no population norm for max HR; neutral

    score = compute_surprise(M, R, D_p, D_pop)

    if sleep_before:
        sleep_ctx = f"You slept {sleep_before}h the night before."
        sleep_ctx += (
            " Well rested! "
            if sleep_before >= 7.5
            else (" Running on fumes." if sleep_before < 6 else "")
        )
    else:
        sleep_ctx = ""

    intensity = (
        " Absolutely maxed out."
        if peak_hr >= 190
        else (
            " Near your limit."
            if peak_hr >= 180
            else " Working hard." if peak_hr >= 170 else " A solid effort."
        )
    )

    return Insight(
        id="peak_hr_context",
        tier=1,
        card_type="stat",
        headline=f"{peak_hr} bpm",
        subtext=f"Your highest heart rate — {activity_type} on {peak_date.strftime('%b %d, %Y')}. {sleep_ctx} {intensity}",
        data={
            "peak_hr": peak_hr,
            "peak_date": peak_date.strftime("%B %d, %Y"),
            "activity_type": activity_type,
            "sleep_before_hrs": sleep_before,
            "typical_max": round(typical_max, 0),
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="hr",
        emoji="‍",
        headline_stat={
            "metric": "peak_hr_bpm",
            "value": peak_hr,
            "unit": "bpm",
            "direction": "high",
        },
        context={
            "activity_type": activity_type,
            "sleep_before_hrs": sleep_before,
            "typical_max": round(typical_max, 0),
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "achievement",
        },
    )


# =============================================================================
# 2. RESTING HR TREND
# =============================================================================


def compute_rhr_trend(
    wellness: pd.DataFrame,
    residuals: Optional[dict] = None,
) -> Insight:
    """Detect meaningful change in resting HR over the year."""

    rhr = wellness[wellness["resting_hr"].notna()].copy()
    if len(rhr) < 60:
        return _unavailable("rhr_trend", "Not enough RHR data (need 60+ days)")

    mid = rhr["date"].median()
    h1 = rhr[rhr["date"] <= mid]["resting_hr"].mean()
    h2 = rhr[rhr["date"] > mid]["resting_hr"].mean()
    delta = h2 - h1

    x = (rhr["date"] - rhr["date"].min()).dt.days.values
    y = rhr["resting_hr"].values
    reg = linregress(x, y)
    trend_change = reg.slope * x.max()

    if abs(delta) < 2 and abs(trend_change) < 2:
        return _unavailable("rhr_trend", "RHR change too small to be interesting")

    improving = delta < 0
    change_bpm = abs(round(delta, 1))

    M = magnitude_raw(change_bpm, 15.0)  # 15 bpm = spec effect_max
    R = reliability_r_squared_proxy(reg.rvalue)
    D_p = pd_score(h2, rhr["resting_hr"])
    D_pop = 0.5  # trend is personal; no pop norm for delta

    score = compute_surprise(M, R, D_p, D_pop)

    monthly = (
        rhr.groupby(rhr["date"].dt.to_period("M"))["resting_hr"].mean().reset_index()
    )
    monthly["date_str"] = monthly["date"].astype(str)

    headline = f"-{change_bpm} bpm" if improving else f"+{change_bpm} bpm"
    subtext = (
        f"Your resting HR dropped {change_bpm} bpm from the first half to the second. Your heart got more efficient."
        if improving
        else f"Your resting HR climbed {change_bpm} bpm over the year. Stress, less cardio, or seasonal changes can all do this."
    )

    return Insight(
        id="rhr_trend",
        tier=1,
        card_type="stat_with_chart",
        headline=headline,
        subtext=subtext,
        data={
            "h1_avg": round(h1, 1),
            "h2_avg": round(h2, 1),
            "delta": round(delta, 1),
            "improving": improving,
            "chart_dates": monthly["date_str"].tolist(),
            "chart_values": monthly["resting_hr"].round(1).tolist(),
            "chart_type": "line",
            "chart_label": "Monthly Avg Resting HR (bpm)",
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="hr",
        emoji="",
        headline_stat={
            "metric": "rhr_change_bpm",
            "value": round(delta, 1),
            "unit": "bpm",
            "direction": "down" if improving else "up",
        },
        context={
            "h1_avg": round(h1, 1),
            "h2_avg": round(h2, 1),
            "improving": improving,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "discovery",
        },
    )


# =============================================================================
# 3. BEST STREAK
# =============================================================================


def compute_best_streak(
    wellness: pd.DataFrame,
    residuals: Optional[dict] = None,
) -> Insight:
    """Find longest consecutive step-goal streak."""

    goal_data = (
        wellness[
            wellness["hit_goal"].notna()
            & wellness["step_goal"].notna()
            & (wellness["step_goal"] > 0)
        ]
        .copy()
        .sort_values("date")
    )

    if len(goal_data) < 7:
        return _unavailable("best_streak", "Not enough step goal data")

    best_len = 0
    best_start = None
    cur_len = 0
    cur_start = None

    for _, row in goal_data.iterrows():
        if row["hit_goal"]:
            if cur_len == 0:
                cur_start = row["date"]
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
        else:
            cur_len = 0
            cur_start = None

    if best_len < MIN_STREAK_DAYS:
        return _unavailable("best_streak", f"No streak ≥ {MIN_STREAK_DAYS} days found")

    streak_end = best_start + pd.Timedelta(days=best_len - 1)
    date_range = f"{best_start.strftime('%b %d')} – {streak_end.strftime('%b %d, %Y')}"
    hit_rate = goal_data["hit_goal"].mean()

    M = magnitude_raw(best_len, 30.0)
    R = reliability_count(best_len, MIN_STREAK_DAYS)
    D_p = pd_score(best_len, goal_data["hit_goal"].rolling(7).sum().dropna())
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    encouragement = (
        "A whole month! Legendary consistency."
        if best_len >= 30
        else (
            "Two solid weeks of commitment."
            if best_len >= 14
            else (
                "A full week. That's discipline."
                if best_len >= 7
                else "Keep building that streak."
            )
        )
    )

    return Insight(
        id="best_streak",
        tier=1,
        card_type="stat",
        headline=f"{best_len} days",
        subtext=f"Your longest step-goal streak: {date_range}. {encouragement} You hit your goal on {round(hit_rate * 100, 0):.0f}% of all tracked days.",
        data={
            "streak_days": best_len,
            "streak_start": date_range,
            "hit_rate_pct": round(hit_rate * 100, 1),
            "total_days_tracked": len(goal_data),
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="steps",
        emoji="",
        headline_stat={
            "metric": "streak_days",
            "value": best_len,
            "unit": "days",
            "direction": "high",
        },
        context={"date_range": date_range, "hit_rate_pct": round(hit_rate * 100, 1)},
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "achievement",
        },
    )


# =============================================================================
# 4. WORST SLEEP NIGHT
# =============================================================================


def compute_worst_sleep(
    sleep: pd.DataFrame,
    wellness: pd.DataFrame,
    residuals: Optional[dict] = None,
) -> Insight:
    """Find the worst sleep night and what happened the next day."""

    if len(sleep) < 14:
        return _unavailable("worst_sleep", "Not enough sleep data")

    worst_row = sleep.loc[sleep["duration_hrs"].idxmin()]
    worst_hrs = round(worst_row["duration_hrs"], 1)
    worst_date = worst_row["date"]

    next_day = worst_date + pd.Timedelta(days=1)
    next_wellness = wellness[wellness["date"].dt.date == next_day.date()]
    avg_steps = wellness["steps"].mean()

    next_day_steps = None
    if not next_wellness.empty:
        next_day_steps = next_wellness["steps"].iloc[0]

    avg_sleep = sleep["duration_hrs"].mean()
    deficit = avg_sleep - worst_hrs

    if next_day_steps and avg_steps:
        step_impact = (next_day_steps - avg_steps) / avg_steps
        impact_str = f"The next day you walked {int(next_day_steps):,} steps"
        impact_str += (
            f" — {abs(step_impact):.0%} fewer than your average. The body remembers."
            if step_impact < -0.2
            else (
                f" — somehow {step_impact:.0%} more than usual. Impressive resilience."
                if step_impact > 0.2
                else " — about average. You pushed through."
            )
        )
    else:
        impact_str = f"Your average is {avg_sleep:.1f}h. This night was {deficit:.1f}h below that."

    M = magnitude_raw(deficit, 3.0)
    R = reliability_count(len(sleep), 14)
    D_p = pd_score(worst_hrs, sleep["duration_hrs"])
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="worst_sleep",
        tier=1,
        card_type="stat",
        headline=f"{worst_hrs}h sleep",
        subtext=f"Your worst night — {worst_date.strftime('%A, %b %d, %Y')}. {impact_str}",
        data={
            "worst_hrs": worst_hrs,
            "worst_date": worst_date.strftime("%B %d, %Y"),
            "worst_day_of_week": worst_date.strftime("%A"),
            "avg_sleep_hrs": round(avg_sleep, 1),
            "next_day_steps": int(next_day_steps) if next_day_steps else None,
            "avg_steps": round(avg_steps, 0) if avg_steps else None,
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="sleep",
        emoji="",
        headline_stat={
            "metric": "worst_sleep_hrs",
            "value": worst_hrs,
            "unit": "hrs",
            "direction": "low",
        },
        context={
            "avg_sleep": round(avg_sleep, 1),
            "deficit": round(deficit, 1),
            "next_day_steps": int(next_day_steps) if next_day_steps else None,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "discovery",
        },
    )


# =============================================================================
# 5. SLEEP → NEXT-DAY STEPS CORRELATION
# =============================================================================


def compute_sleep_step_correlation(
    sleep: pd.DataFrame,
    wellness: pd.DataFrame,
    residuals: Optional[dict] = None,
) -> Insight:
    """Correlate sleep duration with next-day step count."""

    if len(sleep) < 30 or wellness.empty:
        return _unavailable("sleep_step_correlation", "Need 30+ nights of sleep data")

    merged = sleep[["date", "duration_hrs", "next_date"]].copy()
    merged = merged.merge(
        wellness[["date", "steps"]].rename(
            columns={"date": "next_date", "steps": "next_day_steps"}
        ),
        on="next_date",
        how="inner",
    ).dropna(subset=["duration_hrs", "next_day_steps"])

    if len(merged) < 20:
        return _unavailable("sleep_step_correlation", "Not enough overlapping data")

    r, p_value = pearsonr(merged["duration_hrs"], merged["next_day_steps"])

    if abs(r) < 0.15 or p_value > 0.10:
        return _unavailable(
            "sleep_step_correlation",
            f"Correlation too weak (r={r:.2f}, p={p_value:.2f})",
        )

    threshold = merged["duration_hrs"].median()
    good_sleep = merged[merged["duration_hrs"] >= threshold]["next_day_steps"].mean()
    poor_sleep = merged[merged["duration_hrs"] < threshold]["next_day_steps"].mean()

    if poor_sleep <= 0:
        return _unavailable("sleep_step_correlation", "Cannot compute pct difference")

    pct_diff = (good_sleep - poor_sleep) / poor_sleep
    direction = "more" if pct_diff > 0 else "fewer"

    M = magnitude_raw(abs(r), 1.0)
    R = reliability_correlation(r, p_value)
    D_p = pd_score(
        abs(pct_diff), pd.Series([0.1, 0.2, 0.15])
    )  # rough personal baseline
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="sleep_step_correlation",
        tier=1,
        card_type="stat_with_chart",
        headline=f"{abs(pct_diff):.0%} {direction} steps",
        subtext=f"When you sleep ≥{threshold:.1f}h, you walk {abs(pct_diff):.0%} {direction} steps the next day. Sleep is your performance lever.",
        data={
            "r": round(r, 3),
            "p_value": round(p_value, 4),
            "threshold_hrs": round(threshold, 1),
            "good_sleep_steps": round(good_sleep, 0),
            "poor_sleep_steps": round(poor_sleep, 0),
            "pct_diff": round(pct_diff, 3),
            "chart_type": "scatter",
            "chart_x": merged["duration_hrs"].round(1).tolist(),
            "chart_y": merged["next_day_steps"].astype(int).tolist(),
            "chart_x_label": "Sleep Duration (hrs)",
            "chart_y_label": "Next Day Steps",
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="sleep",
        emoji="",
        headline_stat={
            "metric": "sleep_step_pct_diff",
            "value": round(abs(pct_diff) * 100, 1),
            "unit": "%",
            "direction": direction,
        },
        context={
            "r": round(r, 3),
            "threshold_hrs": round(threshold, 1),
            "good_steps": round(good_sleep, 0),
            "poor_steps": round(poor_sleep, 0),
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "discovery",
        },
    )


# =============================================================================
# 6. ACTIVITY TREND (H1 vs H2)
# =============================================================================


def compute_activity_trend(
    wellness: pd.DataFrame,
    residuals: Optional[dict] = None,
) -> Insight:
    """Compare first half vs second half of tracked period."""

    if len(wellness) < 60:
        return _unavailable("activity_trend", "Need 60+ days of data")

    ws = wellness.sort_values("date")
    mid = len(ws) // 2
    h1 = ws.iloc[:mid]
    h2 = ws.iloc[mid:]

    h1_steps = h1["steps"].mean()
    h2_steps = h2["steps"].mean()

    if h1_steps == 0:
        return _unavailable("activity_trend", "First half has no step data")

    pct_change = (h2_steps - h1_steps) / h1_steps

    if abs(pct_change) < 0.05:
        return _unavailable("activity_trend", "Change < 5% — not interesting enough")

    improving = pct_change > 0
    direction = "more" if improving else "less"

    M = magnitude_raw(abs(pct_change), 0.50)  # 50% = spec effect_max
    R = reliability_count(len(wellness), 60)
    D_p = pd_score(h2_steps, wellness["steps"])
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    monthly = (
        wellness.groupby(wellness["date"].dt.to_period("M"))["steps"]
        .mean()
        .reset_index()
    )
    monthly["date_str"] = monthly["date"].astype(str)

    return Insight(
        id="activity_trend",
        tier=1,
        card_type="stat_with_chart",
        headline=f"{abs(pct_change):.0%} {direction} active",
        subtext=f"You averaged {h1_steps:,.0f} steps/day in the first half, then {h2_steps:,.0f} in the second. {'Building momentum!' if improving else 'Life got in the way — it happens.'}",
        data={
            "h1_steps": round(h1_steps, 0),
            "h2_steps": round(h2_steps, 0),
            "pct_change": round(pct_change, 3),
            "improving": improving,
            "h1_period": h1["date"].iloc[0].strftime("%b %Y"),
            "h2_period": h2["date"].iloc[-1].strftime("%b %Y"),
            "chart_type": "bar",
            "chart_dates": monthly["date_str"].tolist(),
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
        emoji="",
        headline_stat={
            "metric": "activity_trend_pct",
            "value": round(pct_change * 100, 1),
            "unit": "%",
            "direction": "up" if improving else "down",
        },
        context={
            "h1_steps": round(h1_steps, 0),
            "h2_steps": round(h2_steps, 0),
            "improving": improving,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "discovery",
        },
    )


# =============================================================================
# 7. BEST SINGLE STEP DAY
# =============================================================================


def compute_best_step_day(
    wellness: pd.DataFrame,
    residuals: Optional[dict] = None,
) -> Insight:
    """Find the single best steps day."""

    if wellness.empty or wellness["steps"].isna().all():
        return _unavailable("best_step_day", "No step data")

    best_row = wellness.loc[wellness["steps"].idxmax()]
    best_steps = int(best_row["steps"])
    best_date = best_row["date"]
    avg_steps = wellness["steps"].mean()

    ratio = best_steps / avg_steps if avg_steps > 0 else 1
    if ratio < 1.5:
        return _unavailable("best_step_day", "Best day not significantly above average")

    miles = best_steps * 2.5 / 5280

    M = magnitude_raw(ratio - 1, 2.0)  # 3× average = saturates
    R = reliability_count(len(wellness), 30)
    D_p = pd_score(best_steps, wellness["steps"])
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="best_step_day",
        tier=1,
        card_type="stat",
        headline=f"{best_steps:,} steps",
        subtext=f"Your biggest day — {best_date.strftime('%A, %B %d, %Y')}. That's ~{miles:.1f} miles and {ratio:.1f}× your daily average.",
        data={
            "best_steps": best_steps,
            "best_date": best_date.strftime("%B %d, %Y"),
            "best_day_of_week": best_date.strftime("%A"),
            "avg_steps": round(avg_steps, 0),
            "ratio": round(ratio, 1),
            "miles": round(miles, 1),
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="steps",
        emoji="",
        headline_stat={
            "metric": "best_step_day",
            "value": best_steps,
            "unit": "steps",
            "direction": "high",
        },
        context={
            "avg_steps": round(avg_steps, 0),
            "ratio": round(ratio, 1),
            "miles": round(miles, 1),
            "date": best_date.strftime("%B %d, %Y"),
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "achievement",
        },
    )


# =============================================================================
# HELPERS
# =============================================================================


def reliability_r_squared_proxy(rvalue: float) -> float:
    return min(rvalue**2, 1.0)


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
