"""
scoring.py — Surprise score computation.

Formula:  surprise(f) = M^0.30 * R^0.20 * D_p^0.25 * D_pop^0.25

All four components must be in [0, 1].
If any component is 0.0 the geometric mean collapses to 0.0 — this is intentional.
Set component floor values carefully; only use 0.0 when you want suppression.
"""

from __future__ import annotations

import pandas as pd

from .config import (
    W_MAGNITUDE,
    W_RELIABILITY,
    W_PERSONAL_DELTA,
    W_POPULATION_DELTA,
    EFFECT_MAX,
)
from .stats_utils import normal_cdf

# =============================================================================
# CORE FORMULA
# =============================================================================


def compute_surprise(M: float, R: float, D_p: float, D_pop: float) -> float:
    """
    Weighted geometric mean of four components.
    Returns a value in [0, 1].
    Any component == 0.0 → result is 0.0 (quality gate).
    """
    if any(c <= 0.0 for c in (M, R, D_p, D_pop)):
        # Use near-zero floor so log doesn't blow up, but keep score tiny
        M = max(M, 1e-6)
        R = max(R, 1e-6)
        D_p = max(D_p, 1e-6)
        D_pop = max(D_pop, 1e-6)

    try:
        score = (
            M**W_MAGNITUDE
            * R**W_RELIABILITY
            * D_p**W_PERSONAL_DELTA
            * D_pop**W_POPULATION_DELTA
        )
    except Exception:
        return 0.0

    return min(float(score), 1.0)


# =============================================================================
# COMPONENT HELPERS — call these from insight generators
# =============================================================================


def magnitude(effect_value: float, effect_key: str) -> float:
    """
    Normalise an effect size against its domain-specific maximum.
    effect_key: one of the keys in config.EFFECT_MAX
    """
    effect_max = EFFECT_MAX.get(effect_key, 1.0)
    return min(abs(effect_value) / effect_max, 1.0)


def magnitude_raw(effect_value: float, effect_max: float) -> float:
    """Normalise against a caller-supplied maximum."""
    return min(abs(effect_value) / max(effect_max, 1e-9), 1.0)


def reliability_correlation(pearson_r: float, p_value: float) -> float:
    """Reliability for correlation / regression insights."""
    return min(abs(pearson_r) * (1.0 - p_value), 1.0)


def reliability_r_squared(r_squared: float) -> float:
    """Reliability for trend / OLS insights."""
    return min(float(r_squared), 1.0)


def reliability_count(observed_count: int, n_threshold: int) -> float:
    """Reliability for count / streak insights."""
    return min(observed_count / max(n_threshold, 1), 1.0)


def reliability_z(z_score: float, z_max: float = 4.0) -> float:
    """Reliability for anomaly insights (consistent with anomaly_score)."""
    return min(abs(z_score) / z_max, 1.0)


def personal_delta(current_value: float, historical_values: pd.Series) -> float:
    """
    How far is current_value from the user's own historical baseline?
    2-sigma deviation from personal history scores 1.0.
    """
    if historical_values is None or len(historical_values) < 2:
        return 0.5  # unknown personal history → neutral

    mu_p = historical_values.mean()
    sigma_p = historical_values.std()
    if sigma_p <= 0:
        return 0.5

    return min(abs(current_value - mu_p) / (2.0 * sigma_p), 1.0)


def population_delta(
    user_value: float,
    metric: str,
    age_band: str,
    gender: str,
) -> tuple[float, float]:
    """
    Compare user_value to age/gender population norms.
    Returns (d_pop [0,1], percentile [0,100]).

    Metrics: 'resting_heart_rate', 'steps_per_day', 'sleep_hours'
    """
    from .norms import POPULATION_NORMS

    norm_key = (age_band, gender.lower())
    norms = POPULATION_NORMS.get(metric, {})
    norm = norms.get(norm_key) or norms.get("all")

    if not norm:
        return 0.5, 50.0  # unknown norms → neutral

    mu_pop, sigma_pop = norm

    # For RHR: lower is better — flip sign so lower user value → positive z
    if metric == "resting_heart_rate":
        z_pop = (mu_pop - user_value) / max(sigma_pop, 1e-9)
    else:
        z_pop = (user_value - mu_pop) / max(sigma_pop, 1e-9)

    d_pop = min(abs(z_pop) / EFFECT_MAX["population_z"], 1.0)

    # Percentile (higher = better, regardless of metric direction)
    if metric == "resting_heart_rate":
        percentile = (1.0 - normal_cdf(z_pop)) * 100.0
    else:
        percentile = normal_cdf(z_pop) * 100.0

    return d_pop, round(percentile, 1)
