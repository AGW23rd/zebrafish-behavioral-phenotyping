import numpy as np
import pandas as pd
import pytest

from zebrapheno import Arena, Rule, apply_rule, label_detections, longest_tracks, well_metrics
from zebrapheno.simulate import simulate

WELL = pd.DataFrame(dict(video=["v"], well=[1], cx=[300.0], cy=[300.0]))
A = Arena(min_detections=1)


def track(x, y=None, frames=None, oid=1):
    x = np.asarray(x, float)
    return pd.DataFrame(dict(video="v", object_id=oid, confidence=0.9,
                             frame_id=np.arange(len(x)) if frames is None else frames,
                             cx=x, cy=np.full(len(x), 300.0) if y is None else y))


def metrics(d):
    return well_metrics(label_detections(d, WELL, A), arena=A).iloc[0]


def test_constant_speed_is_recovered():
    m = metrics(track(200 + 2.0 * np.arange(100)))
    assert m.mean_speed_mm_s == pytest.approx(2 * 20 / A.px_per_mm, rel=0.05)
    assert m.stop_fraction == 0


def test_jitter_is_not_swimming():
    rng = np.random.default_rng(0)
    m = metrics(track(300 + rng.normal(0, 0.15, 400), 300 + rng.normal(0, 0.15, 400)))
    assert m.mean_speed_mm_s == 0
    assert m.stop_fraction == 1


def test_gap_is_never_bridged():
    # 100 px away after a 50-frame gap: no step, no speed
    d = track(np.r_[np.full(20, 250.0), np.full(20, 350.0)], frames=np.r_[0:20, 70:90])
    lab = label_detections(d, WELL, A)
    assert lab.segment.nunique() == 2
    assert lab.step_px.max() == 0


def test_identity_jump_is_not_swimming():
    lab = label_detections(track(np.r_[np.full(20, 200.0), np.full(20, 320.0)]), WELL, A)
    assert np.nanmax(lab.step_px) == 0


def test_stop_fraction_ignores_frames_without_speed():
    """A still larva is 100 % stopped however often the tracker loses it."""
    whole = track(np.full(120, 300.0))
    broken = whole.assign(object_id=np.repeat(np.arange(12), 10))
    assert metrics(whole).stop_fraction == 1
    assert metrics(broken).stop_fraction == 1
    assert metrics(broken).frac_speed_undefined > metrics(whole).frac_speed_undefined


def test_zones_have_equal_area():
    rng = np.random.default_rng(1)
    r, t = A.radius_px * np.sqrt(rng.random(40000)), rng.uniform(0, 2 * np.pi, 40000)
    d = track(300 + r * np.cos(t), 300 + r * np.sin(t))
    assert metrics(d).thigmotaxis_index == pytest.approx(0.5, abs=0.01)


def test_input_errors_are_explained():
    with pytest.raises(ValueError, match="no well centres"):
        label_detections(track([300.0]).assign(video="other"), WELL, A)
    with pytest.raises(ValueError, match="same frame"):
        label_detections(track([300.0, 301.0], frames=[0, 0]), WELL, A)


def test_rule_recomputes_length_after_confidence_cut():
    d = track(np.full(12, 300.0))
    d.loc[:4, "confidence"] = 0.3
    assert len(apply_rule(d, Rule(0.5, 10))) == 0
    assert len(apply_rule(d, Rule(0.0, 10))) == 12
    assert Rule.parse("0.5:10") == Rule(0.5, 10)


def test_longest_tracks_keeps_the_longest():
    d = pd.concat([track(np.full(30, 300.0), oid=1), track(np.full(5, 310.0), oid=2)])
    assert set(longest_tracks(d).object_id) <= {1, 2}
    assert 1 in set(longest_tracks(d).object_id)


def test_simulated_speeds_rank_like_the_truth():
    d, wells, design, truth = simulate(dict(fast=1.2, slow=0.5), plates=3, seconds=90, seed=3)
    arena = Arena(min_detections=200)
    m = well_metrics(label_detections(d, wells, arena), arena=arena).merge(truth, on=["video", "well"])
    assert m.mean_speed_mm_s.corr(m.true_speed_mm_s, method="spearman") > 0.8
