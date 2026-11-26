"""k-suppression for the aggregate replay report. Same rules as src/safe_ml.py, re-implemented here."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

K = 10
SUPPRESSED = "suppressed"


def count_k(n: int) -> int | str:
    """A count: zero and K or more are shown, 1..K-1 are suppressed."""
    return int(n) if n == 0 or n >= K else SUPPRESSED


def ratio_k(num: float, den: int) -> float | str:
    """num / den rounded to 4 digits, suppressed when the denominator is below K."""
    if den < K:
        return SUPPRESSED
    value = safe_round(num / den)
    return SUPPRESSED if value is None else value


def rate_k(num: float, den: float, k: int = K) -> float | str:
    """num / den rounded to 4 digits, suppressed unless den is at least k and neither num nor den - num is 1..k-1.

    The rule of `_rate_k` in src/safe_ml.py: a shown share must not give away a small count or its complement.
    """
    if den < k or 0 < num < k or 0 < den - num < k:
        return SUPPRESSED
    value = safe_round(num / den)
    return SUPPRESSED if value is None else value


def per_hour_k(n_events: int, hours: float, n_steps: int) -> float | str:
    """Events per hour. Suppressed when the exposure is under K steps, or when 1..K-1 events occurred."""
    if n_steps < K or 0 < n_events < K or hours <= 0:
        return SUPPRESSED
    if n_events == 0:
        return 0.0
    return round(n_events / hours, 3)


def per_day_k(n_events: int, days: float) -> float | str:
    """Events per day. Suppressed when 1..K-1 events occurred or the period is empty."""
    if 0 < n_events < K or days <= 0:
        return SUPPRESSED
    if n_events == 0:
        return 0.0
    return round(n_events / days, 3)


def stat_k(values: Sequence[float], fn: str) -> float | str:
    """Median or mean of the finite values, suppressed when fewer than K of them exist."""
    if fn not in ("median", "mean"):
        raise ValueError(f"unknown statistic: {fn}")
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < K:
        return SUPPRESSED
    value = np.median(finite) if fn == "median" else np.mean(finite)
    return round(float(value), 3)


def safe_round(x: float, nd: int = 4) -> float | None:
    """A finite float rounded to nd digits, otherwise None."""
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None
