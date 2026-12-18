"""Survival from count sheets, where deaths are known only to an interval.

Counting tanks every few days tells you a larva died *between* two counts, not when. The
hazard ratio therefore comes from a grouped-time proportional-hazards model (binomial GLM
with a complementary log-log link; Prentice & Gloeckler 1978), with interval and trial as
fixed effects. The exponentiated coefficient is an ordinary hazard ratio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def intervals(counts: pd.DataFrame) -> pd.DataFrame:
    """Alive counts (trial, group, day, alive) -> deaths per interval."""
    rows = []
    for (trial, group), g in counts.groupby(["trial", "group"]):
        g = g.sort_values("day").drop_duplicates(["day", "alive"])
        if g.day.duplicated().any():
            raise ValueError(f"two different counts on one day: trial {trial}, group {group}")
        day, alive = g.day.to_numpy(), g.alive.to_numpy()
        if (np.diff(alive) > 0).any():
            raise ValueError(f"count goes up over time: trial {trial}, group {group}")
        rows += [dict(trial=trial, group=group, start=day[i], end=day[i + 1],
                      at_risk=int(alive[i]), died=int(alive[i] - alive[i + 1]))
                 for i in range(len(g) - 1)]
    return pd.DataFrame(rows)


def hazard_ratio(iv: pd.DataFrame, group, reference) -> dict:
    """Hazard ratio of ``group`` relative to ``reference``, adjusted for interval and trial."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = iv[iv.group.isin([group, reference]) & (iv.at_risk > 0)].copy()
    d["x"] = (d.group == group).astype(int)
    d["survived"] = d.at_risk - d.died
    d["interval"] = d.start.astype(str) + "-" + d.end.astype(str)
    for name, g in d.groupby("group"):
        if g.died.sum() in (0, g.groupby("trial").at_risk.max().sum()):
            raise ValueError(f"group {name!r} has no deaths or no survivors, so a hazard "
                             "ratio is not estimable; describe it with counts instead")
    trial = " + C(trial)" if d.trial.nunique() > 1 else ""
    fit = smf.glm("died + survived ~ x + C(interval)" + trial, data=d,
                  family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit()
    beta, se = fit.params["x"], fit.bse["x"]
    return dict(hr=float(np.exp(beta)), lo=float(np.exp(beta - 1.96 * se)),
                hi=float(np.exp(beta + 1.96 * se)), p=float(fit.pvalues["x"]))


def survival_table(iv: pd.DataFrame) -> pd.DataFrame:
    """End-of-study survival per group with Wilson 95 % confidence intervals."""
    from statsmodels.stats.proportion import proportion_confint
    first = iv.sort_values("start").groupby(["trial", "group"]).at_risk.first()
    died = iv.groupby(["trial", "group"]).died.sum()
    t = pd.DataFrame(dict(n=first, died=died)).groupby("group").sum()
    t["alive"] = t.n - t.died
    t["survival"] = t.alive / t.n
    t["lo"], t["hi"] = proportion_confint(t.alive, t.n, method="wilson")
    return t.reset_index()
