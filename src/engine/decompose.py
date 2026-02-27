"""
decompose.py — Layer 2: Prophet time-series decomposition.

Decomposes steps, resting_hr, and sleep_duration into:
  trend + weekly seasonality + yearly seasonality + residual

The residual is used by Tier 1 anomaly detection (not the raw values).
Falls back gracefully if Prophet is not installed.
"""

from __future__ import annotations

import pandas as pd

try:
    from prophet import Prophet

    _PROPHET_AVAILABLE = True
except ImportError:
    _PROPHET_AVAILABLE = False
    print("[decompose] Prophet not installed — Tier 1 will use z-scores on raw values.")

from .config import PROPHET_CHANGEPOINT_PRIOR, PROPHET_SEASONALITY_MODE

# =============================================================================
# PUBLIC API
# =============================================================================


def run_decomposition(
    wellness: pd.DataFrame,
    sleep: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """
    Decompose wellness and sleep metrics.

    Returns a dict:
        {
            'steps':      DataFrame with columns: date, y, yhat, trend, weekly, yearly, residual, z_score
            'resting_hr': same shape
            'sleep':      same shape
        }

    If Prophet is not available, residuals fall back to z-scores on raw values.
    """
    results = {}

    # --- steps ---
    if not wellness.empty and "steps" in wellness.columns:
        df_steps = wellness[["date", "steps"]].dropna().rename(columns={"steps": "y"})
        results["steps"] = _decompose_series(df_steps, "steps")

    # --- resting HR ---
    rhr = (
        wellness[wellness["resting_hr"].notna()][["date", "resting_hr"]].rename(
            columns={"resting_hr": "y"}
        )
        if not wellness.empty
        else pd.DataFrame()
    )
    if not rhr.empty:
        results["resting_hr"] = _decompose_series(rhr, "resting_hr")

    # --- sleep duration ---
    if not sleep.empty and "duration_hrs" in sleep.columns:
        df_sleep = (
            sleep[["date", "duration_hrs"]]
            .dropna()
            .rename(columns={"duration_hrs": "y"})
        )
        # Sleep date is the calendar date of the night
        df_sleep["date"] = pd.to_datetime(df_sleep["date"])
        results["sleep"] = _decompose_series(df_sleep, "sleep_duration")

    return results


# =============================================================================
# INTERNAL HELPERS
# =============================================================================


def _decompose_series(df: pd.DataFrame, metric_name: str) -> pd.DataFrame:
    """
    Decompose a two-column DataFrame (date, y) using Prophet.
    Falls back to raw z-score if Prophet not available.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset="date")

    if not _PROPHET_AVAILABLE or len(df) < 30:
        return _fallback_z_score(df, metric_name)

    return _prophet_decompose(df, metric_name)


def _prophet_decompose(df: pd.DataFrame, metric_name: str) -> pd.DataFrame:
    """Fit Prophet and return residuals."""
    df_prophet = df.rename(columns={"date": "ds"})

    try:
        model = Prophet(
            changepoint_prior_scale=PROPHET_CHANGEPOINT_PRIOR,
            seasonality_mode=PROPHET_SEASONALITY_MODE,
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            # Suppress verbose Stan output
            mcmc_samples=0,
        )
        model.add_seasonality(name="weekly", period=7, fourier_order=3)
        model.add_seasonality(name="yearly", period=365.25, fourier_order=10)

        import logging

        logging.getLogger("prophet").setLevel(logging.WARNING)
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

        model.fit(df_prophet)
        forecast = model.predict(df_prophet)

        # Store component columns (fill missing with 0)
        forecast = forecast[["ds", "yhat", "trend", "weekly", "yearly"]].copy()
        forecast.columns = ["date", "yhat", "trend", "weekly", "yearly"]

        merged = df.merge(forecast, on="date", how="left")

        # Residual = actual - (trend + weekly + yearly)
        merged["residual"] = merged["y"] - (
            merged["trend"].fillna(0)
            + merged["weekly"].fillna(0)
            + merged["yearly"].fillna(0)
        )

        # Z-score the residuals
        mu = merged["residual"].mean()
        sigma = merged["residual"].std()
        merged["z_score"] = (merged["residual"] - mu) / max(sigma, 1e-9)
        merged["metric"] = metric_name
        merged["source"] = "prophet"

        return merged

    except Exception as e:
        print(f"[decompose] Prophet failed for {metric_name}: {e} — using fallback")
        return _fallback_z_score(df, metric_name)


def _fallback_z_score(df: pd.DataFrame, metric_name: str) -> pd.DataFrame:
    """
    When Prophet is unavailable, compute z-scores directly on raw values.
    Less accurate (doesn't remove weekday/seasonal patterns) but functional.
    """
    df = df.copy()
    mu = df["y"].mean()
    sigma = df["y"].std()

    df["yhat"] = mu
    df["trend"] = mu
    df["weekly"] = 0.0
    df["yearly"] = 0.0
    df["residual"] = df["y"] - mu
    df["z_score"] = (df["y"] - mu) / max(sigma, 1e-9)
    df["metric"] = metric_name
    df["source"] = "fallback"

    return df


def get_anomalies(decomposed: pd.DataFrame, z_threshold: float = 2.0) -> pd.DataFrame:
    """
    Return rows where |z_score| > z_threshold.
    """
    if decomposed.empty or "z_score" not in decomposed.columns:
        return pd.DataFrame()
    return decomposed[decomposed["z_score"].abs() > z_threshold].copy()
