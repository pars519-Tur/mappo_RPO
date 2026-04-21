"""stats.py

Lightweight statistics utilities used for evaluation reporting.

"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, sqrt
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class WilsonCI:
    """Wilson score confidence interval for a binomial proportion.
    """

    p: float
    lo: float
    hi: float


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> WilsonCI:
    """Wilson score interval for a binomial proportion.
    """

    if n <= 0:
        return WilsonCI(p=float("nan"), lo=float("nan"), hi=float("nan"))

    k = int(k)
    n = int(n)
    phat = k / n

    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z * sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)) / denom

    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return WilsonCI(p=phat, lo=lo, hi=hi)


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> Tuple[float, float]:
    """Two-sided Fisher's test for a 2x2 contingency table.
    """

    a = int(a); b = int(b); c = int(c); d = int(d)

    row1 = a + b
    row2 = c + d
    col1 = a + c
    col2 = b + d
    n = row1 + row2

    if n == 0:
        return float("nan"), float("nan")

    def hyperprob(x: int) -> float:
        return comb(col1, x) * comb(col2, row1 - x) / comb(n, row1)

    p_obs = hyperprob(a)

    x_min = max(0, row1 - col2)
    x_max = min(row1, col1)

    p_val = 0.0
    for x in range(x_min, x_max + 1):
        p_x = hyperprob(x)
        if p_x <= p_obs + 1e-12:
            p_val += p_x

    return float(p_val), float(p_obs)


def bootstrap_ci_mean_diff(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 20000,
    ci: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Bootstrap CI for the difference of means (mean(a) - mean(b)).
    """

    a = np.asarray(a).astype(float)
    b = np.asarray(b).astype(float)
    rng = np.random.default_rng(int(seed))

    n = a.shape[0]
    m = b.shape[0]
    if n == 0 or m == 0:
        return float("nan"), float("nan"), float("nan")

    diffs = np.empty((int(n_boot),), dtype=float)
    for i in range(int(n_boot)):
        sa = rng.choice(a, size=n, replace=True)
        sb = rng.choice(b, size=m, replace=True)
        diffs[i] = sa.mean() - sb.mean()

    alpha = (1.0 - float(ci)) / 2.0
    lo = float(np.quantile(diffs, alpha))
    hi = float(np.quantile(diffs, 1.0 - alpha))
    return lo, hi, float(diffs.mean())


def describe(x: np.ndarray) -> dict:
    """Simple descriptive statistics for a 1D array."""

    x = np.asarray(x).astype(float)
    if x.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "q1": float("nan"), "q3": float("nan")}

    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "median": float(np.median(x)),
        "q1": float(np.quantile(x, 0.25)),
        "q3": float(np.quantile(x, 0.75)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }
