"""Group comparisons that respect how the animals were housed.

Wells on one plate share water, handling, light and recording, so they are not independent
replicates. Three p-values are reported side by side, from least to most conservative:

``p_wells``   Mann-Whitney U, every well treated as independent (shown as a warning)
``p_mixed``   linear mixed model with a random intercept per plate
``p_plates``  Welch t-test on plate means: the plate is the replicate
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as sst

METRICS = ("mean_speed_mm_s", "peak_velocity_mm_s", "peak_accel_mm_s2",
           "bout_freq_per_min", "stop_fraction", "thigmotaxis_index")


def hedges_g(a, b) -> float:
    """Standardised mean difference (a - b) with the small-sample correction."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a) + len(b)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (n - 2))
    return float((a.mean() - b.mean()) / sd * (1 - 3 / (4 * n - 9))) if sd > 0 else np.nan


def _mixed(d, metric, covariates):
    import statsmodels.formula.api as smf
    formula = " + ".join([f"{metric} ~ _a", *covariates])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = smf.mixedlm(formula, d, groups=d["_plate"]).fit(reml=True)
        except (np.linalg.LinAlgError, ValueError):
            return dict(diff=np.nan, lo=np.nan, hi=np.nan, p_mixed=np.nan)
    lo, hi = r.conf_int().loc["_a"]
    return dict(diff=r.params["_a"], lo=lo, hi=hi, p_mixed=r.pvalues["_a"])


def compare_groups(m: pd.DataFrame, group: str = "group", a=None, b=None, plate: str = "video",
                   covariates=(), metrics=METRICS) -> pd.DataFrame:
    """Compare group ``a`` with group ``b``. Uses only wells with ``analysed == True``."""
    d = m[m.analysed] if "analysed" in m else m
    levels = sorted(d[group].dropna().unique())
    if a is None or b is None:
        if len(levels) != 2:
            raise ValueError(f"name the two groups to compare; found {levels}")
        a, b = levels
    d = d[d[group].isin([a, b])].copy()
    d["_a"], d["_plate"] = (d[group] == a).astype(int), d[plate]
    rows = []
    for metric in metrics:
        e = d.dropna(subset=[metric])
        x, y = e.loc[e._a == 1, metric], e.loc[e._a == 0, metric]
        if len(x) < 2 or len(y) < 2:
            continue
        pm = e.groupby(["_plate", "_a"], as_index=False)[metric].mean()
        px, py = pm.loc[pm._a == 1, metric], pm.loc[pm._a == 0, metric]
        row = dict(metric=metric, a=a, b=b, wells_a=len(x), wells_b=len(y),
                   plates_a=len(px), plates_b=len(py), mean_a=x.mean(), mean_b=y.mean(),
                   hedges_g=hedges_g(x, y), p_wells=sst.mannwhitneyu(x, y).pvalue,
                   **_mixed(e, metric, covariates),
                   p_plates=(sst.ttest_ind(px, py, equal_var=False).pvalue
                             if min(len(px), len(py)) > 1 else np.nan))
        if "coverage" in e and metric != "coverage":
            rho, p = sst.spearmanr(e.coverage, e[metric])
            row.update(coverage_rho=rho, coverage_p=p)
        rows.append(row)
    return pd.DataFrame(rows)
