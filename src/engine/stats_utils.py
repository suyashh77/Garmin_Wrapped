"""
Stat helpers with optional SciPy acceleration.

The project can run without SciPy installed. When SciPy is present, we use it.
When it is missing, we fall back to numerically stable NumPy/math equivalents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np

try:
    from scipy import stats as _scipy_stats
except Exception:  # pragma: no cover - optional dependency
    _scipy_stats = None


@dataclass(frozen=True)
class LinRegressResult:
    slope: float
    intercept: float
    rvalue: float
    pvalue: float
    stderr: float


def normal_cdf(z: float) -> float:
    """Normal CDF using erf (no SciPy required)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _as_numeric_vectors(
    x: Iterable[float], y: Iterable[float]
) -> Tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(list(x), dtype=float)
    y_arr = np.asarray(list(y), dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]

    if x_arr.size < 2 or y_arr.size < 2:
        raise ValueError("Need at least two finite data points")
    if x_arr.size != y_arr.size:
        raise ValueError("x and y must have the same length")
    return x_arr, y_arr


def pearsonr(x: Iterable[float], y: Iterable[float]) -> Tuple[float, float]:
    x_arr, y_arr = _as_numeric_vectors(x, y)

    if _scipy_stats is not None:
        r, p = _scipy_stats.pearsonr(x_arr, y_arr)
        return float(r), float(p)

    r = float(np.corrcoef(x_arr, y_arr)[0, 1])
    if math.isnan(r):
        return float("nan"), 1.0

    n = x_arr.size
    if n <= 2:
        return r, 1.0
    if abs(r) >= 1.0:
        return r, 0.0

    # Student-t statistic; p-value approximated with normal CDF fallback.
    t_stat = abs(r) * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))
    p = 2.0 * (1.0 - normal_cdf(t_stat))
    p = max(0.0, min(1.0, p))
    return r, p


def linregress(x: Iterable[float], y: Iterable[float]) -> LinRegressResult:
    x_arr, y_arr = _as_numeric_vectors(x, y)

    if _scipy_stats is not None:
        result = _scipy_stats.linregress(x_arr, y_arr)
        return LinRegressResult(
            slope=float(result.slope),
            intercept=float(result.intercept),
            rvalue=float(result.rvalue),
            pvalue=float(result.pvalue),
            stderr=float(result.stderr),
        )

    x_mean = float(np.mean(x_arr))
    y_mean = float(np.mean(y_arr))
    x_diff = x_arr - x_mean
    y_diff = y_arr - y_mean
    ss_x = float(np.sum(x_diff * x_diff))
    if ss_x <= 0:
        raise ValueError("Cannot regress on constant x")

    slope = float(np.sum(x_diff * y_diff) / ss_x)
    intercept = float(y_mean - slope * x_mean)
    y_pred = slope * x_arr + intercept
    residuals = y_arr - y_pred

    ss_res = float(np.sum(residuals * residuals))
    n = x_arr.size

    if n > 2:
        stderr = float(math.sqrt(max(ss_res, 0.0) / (n - 2) / ss_x))
        if stderr > 0:
            t_stat = abs(slope) / stderr
            pvalue = 2.0 * (1.0 - normal_cdf(t_stat))
            pvalue = max(0.0, min(1.0, pvalue))
        else:
            pvalue = 0.0
    else:
        stderr = 0.0
        pvalue = 1.0

    std_x = float(np.std(x_arr))
    std_y = float(np.std(y_arr))
    if std_x <= 0 or std_y <= 0:
        rvalue = 0.0
    else:
        rvalue = float(np.corrcoef(x_arr, y_arr)[0, 1])
        if math.isnan(rvalue):
            rvalue = 0.0

    return LinRegressResult(
        slope=slope,
        intercept=intercept,
        rvalue=rvalue,
        pvalue=pvalue,
        stderr=stderr,
    )
