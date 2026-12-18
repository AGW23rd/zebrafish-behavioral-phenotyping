"""Simulated plates with a known answer, for tests, teaching and method checks.

**Everything this module makes is invented.** It contains no experimental data and must
never be reported as a result. Its use is the reverse: because the true speed of every
animal is known, it shows whether an analysis recovers the truth.

Larvae alternate between gliding bursts and rests. Detection gets less likely as speed
rises (motion blur), and a larva that jumps too far between two detections comes back with
a new ID, because its new bounding box no longer overlaps the old one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .kinematics import Arena


def plate_wells(video: str, pitch_px: float = 660.0) -> pd.DataFrame:
    """Centres of a 2 x 3 (6-well) plate."""
    return pd.DataFrame([dict(video=video, well=r * 3 + c + 1,
                              cx=340 + c * pitch_px, cy=360 + r * pitch_px)
                         for r in range(2) for c in range(3)])


def _swim(rng, n, activity, arena):
    """One larva: positions (px, relative to the well centre), burst-and-glide."""
    k = arena.px_per_mm / arena.fps
    pos, heading = rng.normal(0, arena.radius_px * 0.4, 2), rng.uniform(0, 2 * np.pi)
    limit, speed = arena.radius_px * 0.96, 0.0
    out = np.empty((n, 2))
    for t in range(n):
        if speed < 1.0 and rng.random() < activity / arena.fps:     # a new bout
            speed, heading = rng.gamma(6, 3.0), heading + rng.normal(0, 0.7)
        step = speed * k
        new = pos + step * np.array([np.cos(heading), np.sin(heading)])
        if np.hypot(*new) > limit:                                  # turn along the wall
            heading += np.pi / 2 * rng.choice([-1, 1])
            new = pos
        out[t] = pos = new
        speed = speed * 0.72 if speed > 0.5 else 0.0                # drag
    return out


def simulate(groups: dict, plates: int = 4, animals: int = 5, seconds: float = 120,
             blur: float = 0.015, jitter_px: float = 0.15, reach_px: float = 14.0,
             plate_sd: float = 0.25, seed: int = 0, arena: Arena = Arena()):
    """``groups`` maps a group name to its mean activity (bouts per second).

    Returns ``(detections, wells, design, truth)``; ``truth`` has the real mean speed of
    every well, measured from the noise-free paths of all its animals.
    """
    rng, n = np.random.default_rng(seed), int(seconds * arena.fps)
    det, wells, design, truth = [], [], [], []
    for group, activity in groups.items():
        for p in range(plates):
            video = f"SIM_{group}_P{p + 1}"
            w = plate_wells(video)
            wells.append(w)
            design.append(dict(video=video, group=group))
            plate_effect, next_id = np.exp(rng.normal(0, plate_sd)), 1
            for _, well in w.iterrows():
                speeds = []
                for _ in range(animals):
                    own = activity * plate_effect * np.exp(rng.normal(0, 0.8))
                    xy = _swim(rng, n, own, arena)
                    step = np.r_[0, np.hypot(*np.diff(xy, axis=0).T)]
                    speeds.append(step.sum() / arena.px_per_mm / seconds)
                    seen = rng.random(n) < 0.97 * np.exp(-blur * step)
                    frames = np.flatnonzero(seen)
                    if not len(frames):
                        continue
                    moved = np.hypot(*np.diff(xy[frames], axis=0).T)
                    ids = next_id + np.cumsum(np.r_[0, moved > reach_px])
                    next_id = ids[-1] + 1
                    obs = xy[frames] + rng.normal(0, jitter_px, (len(frames), 2))
                    det.append(pd.DataFrame(dict(
                        video=video, object_id=ids, frame_id=frames,
                        cx=well.cx + obs[:, 0], cy=well.cy + obs[:, 1],
                        confidence=np.clip(0.8 * np.exp(-0.01 * step[frames])
                                           + rng.normal(0, 0.08, len(frames)), 0.25, 0.99))))
                truth.append(dict(video=video, group=group, well=int(well.well),
                                  true_speed_mm_s=float(np.mean(speeds))))
    return (pd.concat(det, ignore_index=True), pd.concat(wells, ignore_index=True),
            pd.DataFrame(design), pd.DataFrame(truth))
