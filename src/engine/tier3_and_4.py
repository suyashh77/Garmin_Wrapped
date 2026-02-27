"""
Tier 3: Population Comparison Insights
Tier 4: Predictive / Granger-causal Insights

Tier 3 uses scoring.population_delta() for proper percentile calculation.
Tier 4 gates on Granger causality (p < 0.05, ≥ 90 observations) and sets
  language_constraints.causal_language_prohibited = True.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from .insight import Insight
from .norms import STEP_LANDMARKS, SLEEP_RECOMMENDED_HRS
from .scoring import (
    compute_surprise,
    magnitude_raw,
    reliability_count,
    reliability_correlation,
    personal_delta as pd_score,
    population_delta as pop_delta_fn,
)
from .stats_utils import linregress, pearsonr
from .config import MIN_GRANGER_OBS, GRANGER_P_THRESH, MIN_POP_DAYS

# =============================================================================
# TIER 3.1 — STEPS VS LANDMARK
# =============================================================================


def compute_steps_landmark(wellness: pd.DataFrame) -> Insight:
    """Compare cumulative steps to real-world distance landmark."""

    steps_col = "steps"
    valid = wellness[wellness[steps_col] > 0]
    if len(valid) < 30:
        return _unavailable("steps_landmark", "Not enough step data")

    total_steps = int(valid[steps_col].sum())

    # Find largest landmark the user has "beaten"
    landmark = None
    for lm in sorted(STEP_LANDMARKS, key=lambda x: x["steps"], reverse=True):
        if total_steps >= lm["steps"]:
            landmark = lm
            break

    if not landmark:
        landmark = STEP_LANDMARKS[0]
        pct_done = total_steps / landmark["steps"]
        subtext = f"You've covered {total_steps:,} steps — {pct_done:.0%} of the way across the {landmark['name']}. Keep going!"
    else:
        ratio = total_steps / landmark["steps"]
        subtext = f"That's {ratio:.1f}× the steps to walk the {landmark['name']}. {landmark['emoji']}"

    M = magnitude_raw(total_steps / 1_000_000, 53.0)  # 53M = Earth circumference
    R = reliability_count(len(valid), 30)
    D_p = 0.5  # no personal baseline for cumulative steps
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="steps_landmark",
        tier=3,
        card_type="comparison",
        headline=f"{total_steps:,} steps",
        subtext=subtext,
        data={
            "total_steps": total_steps,
            "landmark": landmark["name"],
            "landmark_steps": landmark["steps"],
            "landmark_emoji": landmark["emoji"],
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="steps",
        emoji=landmark["emoji"],
        headline_stat={
            "metric": "total_steps",
            "value": total_steps,
            "unit": "steps",
            "direction": "high",
        },
        context={
            "landmark_name": landmark["name"],
            "landmark_steps": landmark["steps"],
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "achievement",
        },
    )


# =============================================================================
# TIER 3.2 — SLEEP VS RECOMMENDED
# =============================================================================


def compute_sleep_vs_recommended(sleep: pd.DataFrame) -> Insight:
    """Compare mean sleep to the NSF recommended 7.5h."""

    if len(sleep) < MIN_POP_DAYS // 3:
        return _unavailable("sleep_vs_pop", "Not enough sleep nights")

    avg_sleep = sleep["duration_hrs"].mean()
    delta = avg_sleep - SLEEP_RECOMMENDED_HRS

    if abs(delta) < 0.2:
        return _unavailable(
            "sleep_vs_pop",
            "Sleep hours within 0.2h of recommended — not interesting enough",
        )

    direction = "over" if delta > 0 else "under"
    comment = (
        "You're in the golden zone — keep it up."
        if abs(delta) < 0.25
        else (
            "Excellent. Consistent recovery builds resilience."
            if delta > 0.5
            else (
                "Cutting it close most nights."
                if delta < -0.25
                else "You're building a sleep debt. Even 30 extra minutes matters."
            )
        )
    )

    M = magnitude_raw(abs(delta), 3.0)
    R = reliability_count(len(sleep), 30)
    D_p = 0.5
    D_pop = magnitude_raw(abs(delta), 1.5)  # 1.5h off = saturates

    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="sleep_vs_pop",
        tier=3,
        card_type="comparison",
        headline=f"{avg_sleep:.1f}h avg sleep",
        subtext=f"Recommended: 7.5h per night (NSF). On average you're {abs(delta):.1f}h {direction}. {comment}",
        data={
            "avg_sleep": round(avg_sleep, 1),
            "recommended": SLEEP_RECOMMENDED_HRS,
            "delta": round(delta, 1),
            "nights_tracked": len(sleep),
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
            "metric": "avg_sleep_hrs",
            "value": round(avg_sleep, 1),
            "unit": "hrs",
            "direction": "up" if delta > 0 else "down",
        },
        context={
            "recommended_hrs": SLEEP_RECOMMENDED_HRS,
            "delta": round(delta, 1),
            "nights_tracked": len(sleep),
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "comparison",
        },
    )


# =============================================================================
# TIER 3.3 — RHR VS POPULATION
# =============================================================================


def compute_rhr_vs_population(wellness: pd.DataFrame, profile: pd.DataFrame) -> Insight:
    """Compare mean RHR to age/gender population norms."""

    rhr_data = wellness[wellness["resting_hr"].notna()]
    if len(rhr_data) < 30:
        return _unavailable("rhr_vs_pop", "Insufficient RHR data")
    if profile.empty:
        return _unavailable("rhr_vs_pop", "No profile data")

    avg_rhr = rhr_data["resting_hr"].mean()
    age_band = _spec_age_band(profile)
    gender = (
        str(profile["gender"].iloc[0]).lower()
        if "gender" in profile.columns
        else "male"
    )

    d_pop, percentile = pop_delta_fn(avg_rhr, "resting_heart_rate", age_band, gender)

    # For RHR lower = better, so "below average" → high percentile
    better_or_worse = "lower" if avg_rhr < 70 else "higher"
    comment = (
        "Exceptional cardiovascular fitness."
        if percentile >= 90
        else (
            "Better than most people your age."
            if percentile >= 75
            else (
                "Right in the pack for your age group."
                if percentile >= 40
                else "Some room to improve with regular cardio."
            )
        )
    )

    M = magnitude_raw(abs(avg_rhr - 70), 15.0)
    R = reliability_count(len(rhr_data), 60)
    D_p = pd_score(avg_rhr, rhr_data["resting_hr"])

    score = compute_surprise(M, R, D_p, d_pop)

    return Insight(
        id="rhr_vs_pop",
        tier=3,
        card_type="comparison",
        headline=f"{avg_rhr:.0f} bpm RHR",
        subtext=f"Better than {percentile:.0f}% of people your age and gender. {comment}",
        data={
            "avg_rhr": round(avg_rhr, 1),
            "percentile": percentile,
            "age_band": age_band,
            "gender": gender,
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=d_pop,
        available=True,
        topic_tag="hr",
        emoji="",
        headline_stat={
            "metric": "avg_rhr_bpm",
            "value": round(avg_rhr, 1),
            "unit": "bpm",
            "direction": "low",
        },
        context={
            "population_percentile": percentile,
            "age_band": age_band,
            "gender": gender,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "comparison",
        },
    )


# =============================================================================
# TIER 3.4 — CALORIE EXPENDITURE SUMMARY
# =============================================================================


def compute_calorie_summary(wellness: pd.DataFrame) -> Insight:
    """
    Precise caloric expenditure using the three DB columns:
      total_cals  = totalKilocalories  (active + BMR)
      active_cals = activeKilocalories (movement-driven only)
      resting_cals= bmrKilocalories    (basal metabolic rate)
    Falls back to the generic 'calories' column if the precise columns are absent.
    """

    #  Prefer precise columns
    has_total = (
        "total_cals" in wellness.columns and not wellness["total_cals"].isna().all()
    )
    has_active = (
        "active_cals" in wellness.columns and not wellness["active_cals"].isna().all()
    )
    has_bmr = (
        "resting_cals" in wellness.columns and not wellness["resting_cals"].isna().all()
    )

    if has_total:
        valid = wellness[wellness["total_cals"] > 0].copy()
        if len(valid) < 30:
            return _unavailable("calorie_summary", "Not enough calorie data")

        total_expenditure = int(valid["total_cals"].sum())
        avg_total = valid["total_cals"].mean()

        active_total = int(valid["active_cals"].sum()) if has_active else None
        avg_active = valid["active_cals"].mean() if has_active else None
        bmr_total = int(valid["resting_cals"].sum()) if has_bmr else None
        avg_bmr = valid["resting_cals"].mean() if has_bmr else None

        # Chart: monthly avg active kcal/day (more readable than monthly totals)
        monthly_active = (
            (
                valid.groupby(valid["date"].dt.to_period("M"))["active_cals"]
                .mean()
                .reset_index()
            )
            if has_active
            else (
                valid.groupby(valid["date"].dt.to_period("M"))["total_cals"]
                .mean()
                .reset_index()
            )
        )
        monthly_active["date_str"] = monthly_active["date"].astype(str)
        chart_col = "active_cals" if has_active else "total_cals"
        chart_values = monthly_active[chart_col].round(0).tolist()
        chart_label = "Monthly Avg Active kcal/day"

        # Headline = avg active kcal per day (the number people can relate to)
        headline_val = round(avg_active or avg_total, 0)
        headline_metric = (
            "avg_active_kcal_per_day" if avg_active else "avg_total_kcal_per_day"
        )

        # Body: split context
        if active_total and bmr_total:
            active_pct = round(active_total / total_expenditure * 100, 1)
            sub_parts = (
                f"{active_pct}% from movement, {100 - active_pct:.1f}% baseline metabolism. "
                f"Over the year that adds up to {active_total:,} active kcal total."
            )
        else:
            sub_parts = f"Total expenditure this year: {total_expenditure:,} kcal."

        pizzas = (active_total or total_expenditure) / 285

        subtext = (
            f"Your average active burn per day. {sub_parts} "
            f"That's roughly {pizzas:,.0f} pizza slices of energy over the year."
        )

        M = magnitude_raw(avg_active or avg_total, 800.0)

    else:
        #  Legacy fallback
        col = (
            "calories"
            if (
                "calories" in wellness.columns and not wellness["calories"].isna().all()
            )
            else None
        )
        if col is None:
            return _unavailable("calorie_summary", "No calorie data")

        valid = wellness[wellness[col] > 0].copy()
        if len(valid) < 30:
            return _unavailable("calorie_summary", "Not enough calorie data")

        total_expenditure = int(valid[col].sum())
        avg_total = valid[col].mean()
        active_total = bmr_total = avg_active = avg_bmr = None
        pizzas = total_expenditure / 285
        headline_val = round(avg_total, 0)
        headline_metric = "avg_kcal_per_day"
        subtext = (
            f"Your average daily calorie burn. Over the year: {total_expenditure:,} kcal total "
            f"(~{pizzas:,.0f} pizza slices)."
        )
        chart_col = col
        chart_label = "Monthly Avg Calories/day"
        monthly_active = (
            valid.groupby(valid["date"].dt.to_period("M"))[col].mean().reset_index()
        )
        monthly_active["date_str"] = monthly_active["date"].astype(str)
        chart_values = monthly_active[col].round(0).tolist()
        M = magnitude_raw(avg_total, 800.0)

    R = reliability_count(len(valid), 30)
    D_p = 0.5
    D_pop = 0.5
    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="calorie_summary",
        tier=3,
        card_type="stat_with_chart",
        headline=f"{headline_val:,} kcal",
        subtext=subtext,
        data={
            "total_expenditure_kcal": total_expenditure,
            "active_calories_kcal": active_total,
            "bmr_calories_kcal": bmr_total,
            "avg_total_per_day": round(avg_total, 0),
            "avg_active_per_day": round(avg_active, 0) if avg_active else None,
            "avg_bmr_per_day": round(avg_bmr, 0) if avg_bmr else None,
            "pizza_slices": round(pizzas, 0),
            "chart_type": "bar",
            "chart_dates": monthly_active["date_str"].tolist(),
            "chart_values": chart_values,
            "chart_label": chart_label,
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="calories",
        emoji="",
        headline_stat={
            "metric": headline_metric,
            "value": headline_val,
            "unit": "kcal",
            "direction": "high",
        },
        context={
            "total_expenditure_kcal": total_expenditure,
            "active_calories_kcal": active_total,
            "bmr_calories_kcal": bmr_total,
            "avg_active_per_day": round(avg_active, 0) if avg_active else None,
            "pizza_slices": round(pizzas, 0),
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "achievement",
        },
    )


# =============================================================================
# TIER 4.1 — SLEEP → NEXT-DAY STEPS (GRANGER-GATED OLS)
# =============================================================================


def compute_sleep_step_prediction(
    sleep: pd.DataFrame, wellness: pd.DataFrame
) -> Insight:
    """
    Granger-gated: sleep duration is a leading indicator of next-day steps.
    Uses first-differencing on both series for stationarity.
    """

    if len(sleep) < MIN_GRANGER_OBS:
        return _unavailable_t4(
            "sleep_step_prediction", f"Need ≥{MIN_GRANGER_OBS} paired observations"
        )

    # Align sleep with next-day wellness
    merged = _align_lag1(sleep, wellness, "duration_hrs", "steps")
    if len(merged) < MIN_GRANGER_OBS:
        return _unavailable_t4(
            "sleep_step_prediction", "Not enough paired observations after merge"
        )

    # First-difference both series
    merged["d_sleep"] = merged["x"].diff()
    merged["d_steps"] = merged["y"].diff()
    merged = merged.dropna()

    if len(merged) < MIN_GRANGER_OBS:
        return _unavailable_t4(
            "sleep_step_prediction", "Too few obs after differencing"
        )

    # OLS: d_steps ~ d_sleep
    r, p_ols = pearsonr(merged["d_sleep"], merged["d_steps"])

    # Granger gate
    p_granger = _simple_granger(merged["d_sleep"], merged["d_steps"])
    if p_granger > GRANGER_P_THRESH:
        return _unavailable_t4(
            "sleep_step_prediction", f"Granger test not significant (p={p_granger:.3f})"
        )

    reg = linregress(merged["d_sleep"].values, merged["d_steps"].values)
    steps_per_hour = reg.slope

    if abs(r) < 0.10:
        return _unavailable_t4(
            "sleep_step_prediction", "Correlation r < 0.10 after differencing"
        )

    M = magnitude_raw(abs(r), 1.0)
    R = reliability_correlation(r, p_ols)
    D_p = 0.5
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    direction = "more" if steps_per_hour > 0 else "fewer"
    subtext = (
        f"In your data, an extra hour of sleep is followed by "
        f"~{abs(steps_per_hour):,.0f} {direction} steps the next day "
        f"(r={r:.2f}, n={len(merged)})."
    )

    return Insight(
        id="sleep_step_prediction",
        tier=4,
        card_type="prediction",
        headline=f"sleep → steps (r={r:.2f})",
        subtext=subtext,
        data={
            "r": round(r, 3),
            "p_granger": round(p_granger, 4),
            "steps_per_sleep_hour": round(steps_per_hour, 0),
            "n_observations": len(merged),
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
            "metric": "sleep_to_steps_r",
            "value": round(r, 3),
            "unit": "Pearson r",
            "direction": "high",
        },
        context={
            "steps_per_sleep_hour": round(steps_per_hour, 0),
            "n_observations": len(merged),
            "p_granger": round(p_granger, 4),
        },
        language_constraints={
            "causal_language_prohibited": True,
            "suggested_framing": "association",
        },
    )


# =============================================================================
# TIER 4.2 — BEST MONTH PATTERN
# =============================================================================


def compute_best_month_pattern(wellness: pd.DataFrame, sleep: pd.DataFrame) -> Insight:
    """Find the month where steps and sleep excellence co-occur most."""

    if len(wellness) < 90:
        return _unavailable_t4("best_month_pattern", "Need 90+ days of wellness data")

    monthly_steps = wellness.groupby("month")["steps"].mean()
    steps_percentile = monthly_steps.rank(pct=True)

    monthly_sleep = pd.Series(dtype=float)
    if not sleep.empty and len(sleep) >= 30:
        monthly_sleep = sleep.groupby(sleep["date"].dt.month)["duration_hrs"].mean()

    score_series = steps_percentile.copy()
    if not monthly_sleep.empty:
        sleep_percentile = monthly_sleep.rank(pct=True)
        combined = pd.concat([steps_percentile, sleep_percentile], axis=1).dropna()
        if len(combined) >= 3:
            score_series = combined.mean(axis=1)

    best_month = int(score_series.idxmax())
    month_names = {
        1: "January",
        2: "February",
        3: "March",
        4: "April",
        5: "May",
        6: "June",
        7: "July",
        8: "August",
        9: "September",
        10: "October",
        11: "November",
        12: "December",
    }
    month_name = month_names.get(best_month, str(best_month))

    best_steps = round(monthly_steps.get(best_month, 0), 0)
    best_sleep = (
        round(monthly_sleep.get(best_month, 0), 1) if not monthly_sleep.empty else None
    )

    M = 0.6  # pattern insight — always moderate magnitude
    R = reliability_count(len(wellness), 90)
    D_p = 0.5
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    sleep_str = f" and sleeping {best_sleep}h on average" if best_sleep else ""
    subtext = (
        f"In your data, {month_name} is consistently your best month — "
        f"averaging {best_steps:,.0f} steps{sleep_str}."
    )

    return Insight(
        id="best_month_pattern",
        tier=4,
        card_type="prediction",
        headline=f"{month_name} is your peak",
        subtext=subtext,
        data={
            "best_month": best_month,
            "month_name": month_name,
            "avg_steps": best_steps,
            "avg_sleep": best_sleep,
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
            "metric": "best_month_number",
            "value": best_month,
            "unit": "month",
            "direction": "high",
        },
        context={
            "month_name": month_name,
            "avg_steps": best_steps,
            "avg_sleep": best_sleep,
        },
        language_constraints={
            "causal_language_prohibited": True,
            "suggested_framing": "pattern",
        },
    )


# =============================================================================
# INTERNAL HELPERS
# =============================================================================


def _align_lag1(
    df_x: pd.DataFrame,
    df_y: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> pd.DataFrame:
    """Align df_x[x_col] with df_y[y_col] at lag-1 (x on day T, y on day T+1)."""
    dx = df_x[["date", x_col]].rename(columns={x_col: "x"}).copy()
    dy = df_y[["date", y_col]].rename(columns={y_col: "y", "date": "next_date"}).copy()
    dx["next_date"] = pd.to_datetime(dx["date"]) + pd.Timedelta(days=1)
    merged = dx.merge(dy, on="next_date", how="inner").dropna(subset=["x", "y"])
    return merged


def _simple_granger(cause: pd.Series, effect: pd.Series, max_lag: int = 2) -> float:
    """
    Simple F-test Granger causality proxy.
    Compare restricted (AR on effect only) vs unrestricted (AR on effect + lagged cause).
    Returns p-value from F-distribution.
    """
    try:
        from scipy.stats import f as f_dist

        n = len(effect)
        y = effect.values[max_lag:]
        X_r = np.column_stack(
            [
                effect.values[max_lag - lag : -lag if lag else None]
                for lag in range(1, max_lag + 1)
            ]
        )
        X_u = np.column_stack(
            [
                *[
                    effect.values[max_lag - lag : -lag if lag else None]
                    for lag in range(1, max_lag + 1)
                ],
                *[
                    cause.values[max_lag - lag : -lag if lag else None]
                    for lag in range(1, max_lag + 1)
                ],
            ]
        )

        def ssr(X, y):
            beta, _, _, _ = np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)
            pred = np.c_[np.ones(len(y)), X] @ beta
            return np.sum((y - pred) ** 2)

        ssr_r = ssr(X_r, y)
        ssr_u = ssr(X_u, y)

        q = max_lag  # restrictions
        k = X_u.shape[1] + 1
        F = ((ssr_r - ssr_u) / q) / (ssr_u / (n - k))
        p = 1 - f_dist.cdf(F, q, n - k)
        return float(p)

    except Exception:
        return 1.0  # fail safe: treat as not significant


def _spec_age_band(profile: pd.DataFrame) -> str:
    """Convert profile age to spec age band."""
    try:
        age = int(profile["age"].iloc[0])
        if age < 30:
            return "18-29"
        if age < 40:
            return "30-39"
        if age < 50:
            return "40-49"
        if age < 60:
            return "50-59"
        return "60+"
    except Exception:
        return "30-39"


def _unavailable(insight_id: str, reason: str) -> Insight:
    return Insight(
        id=insight_id,
        tier=3,
        card_type="comparison",
        headline="",
        subtext=reason,
        available=False,
        surprise_score=0.0,
    )


def _unavailable_t4(insight_id: str, reason: str) -> Insight:
    return Insight(
        id=insight_id,
        tier=4,
        card_type="prediction",
        headline="",
        subtext=reason,
        available=False,
        surprise_score=0.0,
    )


# =============================================================================
# TIER 3.5 — VO2 MAX TREND
# =============================================================================


def compute_vo2max_trend(wellness: pd.DataFrame) -> Insight:
    """Track Garmin's estimated VO2 max over the tracked period.

    Garmin stores vo2MaxValue in the wellness/UDS tables.
    We look for a column named vo2_max or vo2max_value.
    """
    vo2_col = None
    for candidate in ("vo2_max", "vo2max_value", "vo2MaxValue"):
        if candidate in wellness.columns and not wellness[candidate].isna().all():
            vo2_col = candidate
            break

    if vo2_col is None:
        return _unavailable("vo2max_trend", "VO2 max not available in this dataset")

    vo2_data = wellness[wellness[vo2_col].notna() & (wellness[vo2_col] > 0)].copy()
    if len(vo2_data) < 30:
        return _unavailable("vo2max_trend", "Not enough VO2 max readings (need 30+)")

    first_val = vo2_data[vo2_col].iloc[0]
    last_val = vo2_data[vo2_col].iloc[-1]
    best_val = vo2_data[vo2_col].max()
    current_val = round(last_val, 1)
    delta = round(last_val - first_val, 1)

    x = (vo2_data["date"] - vo2_data["date"].min()).dt.days.values
    reg = linregress(x, vo2_data[vo2_col].values)
    trend_bpm_per_year = round(reg.slope * 365, 1)

    improving = delta > 0
    direction = "up" if improving else "down"

    # Fitness category (ml/kg/min, generic male/female bands)
    cat = (
        "elite" if current_val >= 55
        else "excellent" if current_val >= 48
        else "good" if current_val >= 42
        else "average" if current_val >= 35
        else "below average"
    )
    comment = {
        "elite": "Elite-tier cardiovascular fitness.",
        "excellent": "Excellent aerobic capacity — top tier for your age.",
        "good": "Good fitness. Room to push further.",
        "average": "Solidly average. Consistent cardio will move this.",
        "below average": "Below typical ranges. More Zone 2 work would help.",
    }[cat]

    M = magnitude_raw(abs(delta), 10.0)  # 10 ml/kg/min shift = major
    R = reliability_count(len(vo2_data), 60)
    D_p = pd_score(last_val, vo2_data[vo2_col])
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    monthly = (
        vo2_data.groupby(vo2_data["date"].dt.to_period("M"))[vo2_col]
        .mean()
        .reset_index()
    )
    monthly["date_str"] = monthly["date"].astype(str)

    delta_str = f"+{delta}" if improving else str(delta)
    subtext = (
        f"Your VO2 max went from {round(first_val,1)} to {current_val} ml/kg/min "
        f"({delta_str} over the period). "
        f"Current fitness category: {cat}. {comment}"
    )

    return Insight(
        id="vo2max_trend",
        tier=3,
        card_type="stat_with_chart",
        headline=f"{current_val} ml/kg/min",
        subtext=subtext,
        data={
            "current_vo2max": current_val,
            "first_vo2max": round(first_val, 1),
            "best_vo2max": round(best_val, 1),
            "delta": delta,
            "trend_per_year": trend_bpm_per_year,
            "fitness_category": cat,
            "chart_type": "line",
            "chart_dates": monthly["date_str"].tolist(),
            "chart_values": monthly[vo2_col].round(1).tolist(),
            "chart_label": "VO2 Max (ml/kg/min)",
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="hr",
        emoji="🫁",
        headline_stat={
            "metric": "vo2max_current",
            "value": current_val,
            "unit": "ml/kg/min",
            "direction": direction,
        },
        context={
            "current_vo2max": current_val,
            "delta": delta,
            "fitness_category": cat,
            "trend_per_year": trend_bpm_per_year,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "achievement",
        },
    )


# =============================================================================
# TIER 3.6 — BEST ACTIVITY EVER
# =============================================================================


def compute_best_activity(activities: pd.DataFrame) -> Insight:
    """Find the single most impressive recorded activity (by distance or duration)."""
    if activities.empty:
        return _unavailable("best_activity", "No activities data")

    # Focus on actual movement activities (exclude steps, swimming edge cases)
    movement_types = {
        "running", "cycling", "hiking", "walking", "trail_running",
        "open_water_swimming", "road_biking", "mountain_biking",
    }

    act = activities.copy()
    if "activity_type" in act.columns:
        act["type_lower"] = act["activity_type"].str.lower().str.replace(" ", "_", regex=False)
        movement = act[act["type_lower"].isin(movement_types)]
        if len(movement) < 3:
            movement = act  # fall back to all activities

    if "distance_km" in act.columns:
        valid = act[act["distance_km"].notna() & (act["distance_km"] > 0.5)]
    else:
        valid = act

    if len(valid) < 3:
        return _unavailable("best_activity", "Not enough activity data")

    # Best = furthest distance
    if "distance_km" in valid.columns and not valid["distance_km"].isna().all():
        best_row = valid.loc[valid["distance_km"].idxmax()]
        best_dist_km = round(best_row["distance_km"], 1)
        best_dist_mi = round(best_dist_km * 0.6214, 1)
        best_date = pd.to_datetime(best_row["date"]).strftime("%b %d, %Y")
        activity_type = str(best_row.get("activity_type", "activity")).replace("_", " ").title()
        duration_mins = best_row.get("duration_mins")
        avg_hr = best_row.get("avg_hr")

        headline = f"{best_dist_km} km {activity_type}"
        detail = []
        if duration_mins and duration_mins > 0:
            hrs = int(duration_mins // 60)
            mins = int(duration_mins % 60)
            detail.append(f"{hrs}h {mins}m" if hrs else f"{mins} min")
        if avg_hr and avg_hr > 0:
            detail.append(f"avg {int(avg_hr)} bpm")
        detail_str = " · ".join(detail)

        subtext = (
            f"Your longest {activity_type.lower()} — {best_dist_km} km ({best_dist_mi} mi) "
            f"on {best_date}. {detail_str}. "
            f"You've logged {len(valid)} activities total."
        )

        metric_value = best_dist_km
        metric_unit = "km"
    else:
        return _unavailable("best_activity", "No distance data in activities")

    overall_avg_dist = valid["distance_km"].mean() if "distance_km" in valid.columns else 1
    ratio = best_dist_km / max(overall_avg_dist, 0.1)

    M = magnitude_raw(ratio - 1, 5.0)
    R = reliability_count(len(valid), 10)
    D_p = pd_score(best_dist_km, valid["distance_km"]) if "distance_km" in valid.columns else 0.5
    D_pop = 0.5

    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="best_activity",
        tier=3,
        card_type="stat",
        headline=headline,
        subtext=subtext,
        data={
            "best_distance_km": best_dist_km,
            "best_distance_mi": best_dist_mi,
            "activity_type": activity_type,
            "date": best_date,
            "duration_detail": detail_str,
            "total_activities": len(valid),
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="activities",
        emoji="🏆",
        headline_stat={
            "metric": "best_activity_km",
            "value": metric_value,
            "unit": metric_unit,
            "direction": "high",
        },
        context={
            "best_distance_km": best_dist_km,
            "activity_type": activity_type,
            "total_activities": len(valid),
            "date": best_date,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "achievement",
        },
    )


# =============================================================================
# TIER 3.7 — ACTIVITY TYPE BREAKDOWN
# =============================================================================


def compute_activity_type_breakdown(activities: pd.DataFrame) -> Insight:
    """Which activity type dominates your logged workouts?"""
    if activities.empty or "activity_type" not in activities.columns:
        return _unavailable("activity_type_breakdown", "No activities data")

    type_counts = activities["activity_type"].value_counts()
    if len(type_counts) < 2:
        return _unavailable("activity_type_breakdown", "Need 2+ activity types")

    top_type = str(type_counts.index[0]).replace("_", " ").title()
    top_count = int(type_counts.iloc[0])
    total = len(activities)
    top_pct = round(top_count / total * 100, 0)

    second_type = str(type_counts.index[1]).replace("_", " ").title() if len(type_counts) > 1 else None
    second_count = int(type_counts.iloc[1]) if len(type_counts) > 1 else 0

    # Chart: top 5 types
    top5 = type_counts.head(5)
    chart_labels = [str(t).replace("_", " ").title() for t in top5.index]
    chart_values = top5.values.tolist()

    subtext = (
        f"{top_pct:.0f}% of your {total} logged activities were {top_type} ({top_count} sessions). "
    )
    if second_type:
        subtext += f"Runner-up: {second_type} with {second_count}. "
    subtext += "Your body has a type."

    M = magnitude_raw(top_pct / 100, 1.0)
    R = reliability_count(total, 20)
    D_p = 0.5
    D_pop = 0.5
    score = compute_surprise(M, R, D_p, D_pop)

    return Insight(
        id="activity_type_breakdown",
        tier=3,
        card_type="stat_with_chart",
        headline=f"You're a {top_type}",
        subtext=subtext,
        data={
            "top_type": top_type,
            "top_count": top_count,
            "top_pct": top_pct,
            "total_activities": total,
            "chart_type": "bar",
            "chart_labels": chart_labels,
            "chart_values": chart_values,
            "chart_label": "Activities by Type",
        },
        surprise_score=score,
        magnitude=M,
        reliability=R,
        personal_delta=D_p,
        population_delta=D_pop,
        available=True,
        topic_tag="activities",
        emoji="🏃",
        headline_stat={
            "metric": "top_activity_pct",
            "value": top_pct,
            "unit": "%",
            "direction": "high",
        },
        context={
            "top_type": top_type,
            "top_pct": top_pct,
            "total_activities": total,
        },
        language_constraints={
            "causal_language_prohibited": False,
            "suggested_framing": "identity",
        },
    )

