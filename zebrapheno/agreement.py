"""Do independent observers give the same embryo the same score?

Input is an array, one row per embryo and one column per observer, of scores recorded
*before* any consensus discussion. Complete data only.
"""
from __future__ import annotations

import numpy as np


def icc2(scores) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single rater."""
    m = np.asarray(scores, float)
    n, k = m.shape
    grand, row, col = m.mean(), m.mean(1), m.mean(0)
    ms_row = k * ((row - grand) ** 2).sum() / (n - 1)
    ms_col = n * ((col - grand) ** 2).sum() / (k - 1)
    ms_err = ((m - row[:, None] - col[None, :] + grand) ** 2).sum() / ((n - 1) * (k - 1))
    return float((ms_row - ms_err) / (ms_row + (k - 1) * ms_err + k * (ms_col - ms_err) / n))


def krippendorff_alpha(scores) -> float:
    """Krippendorff's alpha for interval data."""
    m = np.asarray(scores, float)
    n, k = m.shape
    observed = m.var(axis=1, ddof=1).mean()
    expected = m.var(ddof=1)
    return float(1 - observed / expected) if expected > 0 else np.nan


def fleiss_kappa(labels) -> float:
    """Fleiss' kappa for categories (for example quality tiers)."""
    m = np.asarray(labels)
    n, k = m.shape
    counts = np.stack([(m == c).sum(1) for c in np.unique(m)], axis=1)
    agree = ((counts ** 2).sum(1) - k).mean() / (k * (k - 1))
    chance = ((counts.sum(0) / (n * k)) ** 2).sum()
    return float((agree - chance) / (1 - chance)) if chance < 1 else 1.0


def bootstrap_ci(stat, scores, n_boot: int = 2000, seed: int = 0):
    """95 % percentile interval, resampling embryos."""
    m, rng = np.asarray(scores), np.random.default_rng(seed)
    v = [stat(m[rng.integers(0, len(m), len(m))]) for _ in range(n_boot)]
    return tuple(float(q) for q in np.nanpercentile(v, [2.5, 97.5]))
