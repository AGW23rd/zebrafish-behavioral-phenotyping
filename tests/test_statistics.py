import numpy as np
import pandas as pd
import pytest
from scipy import stats

from zebrapheno import agreement, compare_groups, hedges_g, survival


def test_hedges_g_by_hand():
    # means 2 and 5, both SD 1, n = 3 + 3, correction 1 - 3/15
    assert hedges_g([4, 5, 6], [1, 2, 3]) == pytest.approx(3 * 0.8)


def clustered(rng, plates=4, wells=6, plate_sd=1.0):
    rows = []
    for g in "ab":
        for p in range(plates):
            e = rng.normal(0, plate_sd)
            rows += [dict(group=g, video=f"{g}{p}", analysed=True, x=e + rng.normal(0, 0.5))
                     for _ in range(wells)]
    return pd.DataFrame(rows)


def test_well_level_test_cries_wolf_and_plate_level_does_not():
    rng = np.random.default_rng(0)
    r = pd.concat([compare_groups(clustered(rng), metrics=["x"]) for _ in range(150)])
    assert (r.p_wells < 0.05).mean() > 0.25       # no true effect, yet "significant"
    assert (r.p_plates < 0.05).mean() < 0.10


def test_unanalysed_wells_are_left_out():
    m = clustered(np.random.default_rng(1))
    m.loc[m.index[:3], "analysed"] = False
    assert compare_groups(m, metrics=["x"]).wells_a[0] == 21


def counts(groups):
    return pd.DataFrame([dict(trial=t, group=g, day=d, alive=n) for t in (1, 2)
                         for g, series in groups.items() for d, n in series.items()])


def test_hazard_ratio_recovers_a_known_value():
    n, h = 100000, 0.1
    ref = {d: round(n * np.exp(-h * d)) for d in range(0, 11, 2)}
    grp = {d: round(n * np.exp(-3 * h * d)) for d in range(0, 11, 2)}
    iv = survival.intervals(counts(dict(ref=ref, grp=grp)))
    assert survival.hazard_ratio(iv, "grp", "ref")["hr"] == pytest.approx(3, rel=0.02)


def test_hazard_ratio_refuses_total_mortality():
    iv = survival.intervals(counts(dict(ref={0: 20, 5: 15}, all_dead={0: 10, 5: 0})))
    with pytest.raises(ValueError, match="not estimable"):
        survival.hazard_ratio(iv, "all_dead", "ref")


def test_counts_cannot_rise():
    with pytest.raises(ValueError, match="goes up"):
        survival.intervals(counts(dict(g={0: 10, 5: 12})))


def test_icc_matches_shrout_and_fleiss():
    # Shrout & Fleiss (1979), table 2: ICC(2,1) = 0.29
    m = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    assert agreement.icc2(m) == pytest.approx(0.29, abs=0.005)


def test_perfect_and_random_agreement():
    rng = np.random.default_rng(0)
    same = np.repeat(rng.integers(0, 11, (50, 1)), 3, axis=1)
    assert agreement.krippendorff_alpha(same) == 1
    assert agreement.fleiss_kappa(same) == 1
    noise = rng.integers(0, 3, (4000, 3))
    assert agreement.fleiss_kappa(noise) == pytest.approx(0, abs=0.03)
    assert agreement.krippendorff_alpha(noise) == pytest.approx(0, abs=0.03)
