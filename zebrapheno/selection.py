"""Which detections are allowed into the analysis, and what that choice does to it.

Two rules:

``Rule(min_confidence, min_frames)``
    Confidence floor first, then track length recomputed on what survives. Fix both
    numbers from the data-quality distributions *before* looking at any group effect.

``longest_tracks(d)``
    Keep only the N longest tracks per video, with N taken from the 95th percentile of
    tracks per frame. Provided so that ``sensitivity`` can compare it with the rule above.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Rule:
    min_confidence: float = 0.0
    min_frames: int = 1

    @classmethod
    def parse(cls, text: str) -> "Rule":
        """``"0.5:10"`` -> confidence >= 0.5 and at least 10 frames."""
        conf, _, frames = text.partition(":")
        return cls(float(conf), int(frames or 1))

    def __str__(self) -> str:
        return f"conf>={self.min_confidence:g}, frames>={self.min_frames}"


def apply_rule(d: pd.DataFrame, rule: Rule) -> pd.DataFrame:
    if rule.min_confidence > 0:
        if "confidence" not in d.columns:
            raise ValueError("a confidence floor needs a 'confidence' column")
        d = d[d.confidence >= rule.min_confidence]
    n = d.groupby(["video", "object_id"]).frame_id.transform("size")
    return d[n >= rule.min_frames].copy()


def longest_tracks(d: pd.DataFrame, quantile: float = 0.95) -> pd.DataFrame:
    keep = []
    for _, g in d.groupby("video"):
        n = max(int(g.groupby("frame_id").object_id.nunique().quantile(quantile)), 1)
        keep.append(g[g.object_id.isin(g.object_id.value_counts().nlargest(n).index)])
    return pd.concat(keep).copy()
