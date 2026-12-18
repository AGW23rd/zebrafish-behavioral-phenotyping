"""Detections -> jitter-corrected kinematics -> one row per well.

The processing chain, in order:

1. assign each detection to the nearest well centre; drop detections beyond
   ``max_r_norm`` arena radii;
2. split every track into *segments*: runs of consecutive frames inside one well.
   Nothing is ever computed across a gap;
3. smooth position with a centred rolling median inside each segment;
4. discard steps longer than ``step_cap_px`` (identity jumps, not swimming);
5. set steps shorter than ``deadband_px`` to zero (a still larva's bounding box
   still trembles, and that tremble looks like slow swimming);
6. smooth speed with a trailing rolling mean inside each segment.

Tracker IDs are used only to find consecutive frames. They are *not* individuals:
a larva that is lost and found again gets a new ID. The unit of analysis is the well.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED = ("video", "object_id", "frame_id", "cx", "cy")


@dataclass(frozen=True)
class Arena:
    """Recording geometry and processing constants. Measure these for your own rig."""

    fps: float = 20.0
    radius_px: float = 232.0        # well radius in the image
    well_diameter_mm: float = 35.0  # real well diameter (6-well plate)
    max_r_norm: float = 1.10        # detections further out than this are dropped
    median_window: int = 5          # frames, centred, on position
    mean_window: int = 5            # frames, trailing, on speed
    step_cap_px: float = 40.0       # longer steps are identity jumps
    deadband_px: float = 0.6        # shorter steps are bounding-box jitter
    bout_px: float = 3.0            # speed (px/frame) that starts a swim bout
    min_detections: int = 1500      # a well needs at least this many detections ...
    max_frac_outside: float = 0.10  # ... and at most this share outside the arena

    @property
    def px_per_mm(self) -> float:
        return 2 * self.radius_px / self.well_diameter_mm

    @property
    def inner_frac(self) -> float:
        """Radius of the inner zone that gives inner and outer zones equal area."""
        return float(np.sqrt(0.5))


def _check(d: pd.DataFrame, needed) -> None:
    missing = [c for c in needed if c not in d.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")


def _assign_wells(d: pd.DataFrame, wells: pd.DataFrame, arena: Arena) -> pd.DataFrame:
    parts = []
    for video, g in d.groupby("video", sort=False):
        w = wells[wells.video == video]
        if w.empty:
            raise ValueError(f"no well centres for video {video!r}")
        dist = np.hypot(g.cx.to_numpy()[:, None] - w.cx.to_numpy()[None, :],
                        g.cy.to_numpy()[:, None] - w.cy.to_numpy()[None, :])
        near = dist.argmin(axis=1)
        parts.append(g.assign(well=w.well.to_numpy()[near],
                              r_norm=dist[np.arange(len(g)), near] / arena.radius_px))
    return pd.concat(parts, ignore_index=True)


def label_detections(d: pd.DataFrame, wells: pd.DataFrame, arena: Arena = Arena()) -> pd.DataFrame:
    """Add well, zone, segment, corrected step, speed, acceleration and stop flag.

    ``d``      one row per detection: video, object_id, frame_id, cx, cy (pixels)
    ``wells``  one row per well: video, well, cx, cy (pixels)
    """
    _check(d, REQUIRED)
    _check(wells, ("video", "well", "cx", "cy"))
    d = d.sort_values(["video", "object_id", "frame_id"]).reset_index(drop=True)
    if d.duplicated(["video", "object_id", "frame_id"]).any():
        raise ValueError("a track has two detections in the same frame")
    d = _assign_wells(d, wells, arena)
    d = d[d.r_norm <= arena.max_r_norm].reset_index(drop=True)
    d["zone"] = np.where(d.r_norm > arena.inner_frac, "outer", "inner")

    new = ~((d.video == d.video.shift()) & (d.object_id == d.object_id.shift())
            & (d.frame_id - d.frame_id.shift() == 1) & (d.well == d.well.shift()))
    d["segment"] = new.cumsum()     # globally unique and increasing, so order is kept
    seg = d.groupby("segment", sort=False)

    def smooth(col):
        return seg[col].rolling(arena.median_window, center=True, min_periods=1).median().to_numpy()

    d["cx_smooth"], d["cy_smooth"] = smooth("cx"), smooth("cy")
    step = np.hypot(d.cx_smooth - d.cx_smooth.shift(), d.cy_smooth - d.cy_smooth.shift())
    step = step.where(~new & (step <= arena.step_cap_px))
    d["step_px"] = step.where(step.isna() | (step >= arena.deadband_px), 0.0)
    seg = d.groupby("segment", sort=False)
    d["speed_px"] = seg.step_px.rolling(arena.mean_window, min_periods=arena.mean_window).mean().to_numpy()
    d["accel_px"] = d.groupby("segment", sort=False).speed_px.diff()
    # Tolerance: a mean that equals the threshold exactly must not depend on rounding error.
    d["stopped"] = d.speed_px < arena.deadband_px - 1e-9
    d["speed_mm_s"] = d.speed_px * arena.fps / arena.px_per_mm
    return d


def well_metrics(d: pd.DataFrame, design: pd.DataFrame | None = None,
                 video_frames: dict | None = None, arena: Arena = Arena()) -> pd.DataFrame:
    """Collapse labelled detections to one row per well.

    ``design``        optional, one row per video (group, age, plate ...); merged on ``video``
    ``video_frames``  optional {video: frame count}; defaults to last frame_id + 1
    """
    _check(d, ("segment", "step_px", "speed_px", "zone"))
    k = arena.fps / arena.px_per_mm

    s = d.dropna(subset=["speed_px"])
    prev = s.groupby("segment", sort=False).speed_px.shift()
    onset = s[(s.speed_px >= arena.bout_px) & (prev < arena.bout_px)]
    bouts = onset.groupby(["video", "well"]).size()

    frames = d.groupby("video").frame_id.max() + 1
    rows = []
    for (video, well), h in d.groupby(["video", "well"]):
        steps = h.step_px.dropna()
        minutes = len(steps) / arena.fps / 60
        n_frames = (video_frames or {}).get(video, int(frames[video]))
        still = h[h.stopped]
        rows.append(dict(
            video=video, well=well, detections=len(h),
            coverage=len(h) / n_frames,     # mean animals detected per video frame
            frac_outside=float((h.r_norm > 1).mean()),
            thigmotaxis_index=float((h.zone == "outer").mean()),
            thigmotaxis_stopped=float((still.zone == "outer").mean()) if len(still) else np.nan,
            # Only frames with a defined speed count. The first frames of every segment have
            # none; leaving them in the denominator would score them as "moving" and tie the
            # result to how often the tracker lost the animal.
            stop_fraction=(float(h.stopped.sum() / h.speed_px.notna().sum())
                           if h.speed_px.notna().any() else np.nan),
            frac_speed_undefined=float(h.speed_px.isna().mean()),
            mean_speed_mm_s=steps.mean() * k,
            peak_velocity_mm_s=h.speed_px.quantile(0.95) * k,
            peak_accel_mm_s2=h.accel_px.abs().quantile(0.95) * k * arena.fps,
            bout_freq_per_min=bouts.get((video, well), 0) / minutes if minutes else np.nan,
            path_mm_per_min=steps.sum() / arena.px_per_mm / minutes if minutes else np.nan))
    m = pd.DataFrame(rows)
    m["analysed"] = (m.detections >= arena.min_detections) & (m.frac_outside <= arena.max_frac_outside)
    if design is not None:
        _check(design, ("video",))
        if design.video.duplicated().any():
            raise ValueError("design must have one row per video")
        unknown = set(m.video) - set(design.video)
        if unknown:
            raise ValueError(f"videos missing from the design table: {sorted(unknown)}")
        m = m.merge(design, on="video", how="left", validate="many_to_one")
    return m
