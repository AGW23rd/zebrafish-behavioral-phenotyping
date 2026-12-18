"""Run a detector and a tracker over videos and keep *everything* the tracker saw.

No filtering happens here. Selection is a separate, reported step (``selection.py``);
doing it at export time and overwriting the raw file makes it impossible to check later.
Each run also writes a provenance file with settings and software versions.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import cv2
import pandas as pd

TRACKER_SETTINGS = dict(max_age=60, min_hits=3, iou_threshold=0.3,
                        high_thresh=0.3, low_thresh=0.1, distance_weight=0.7)


def track_video(path, detect, tracker, max_frames=None) -> tuple[pd.DataFrame, dict]:
    """``detect(frame)`` returns whatever ``tracker.update`` accepts."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    info = dict(video=Path(path).stem, fps=cap.get(cv2.CAP_PROP_FPS),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                frames_in_file=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    frame_id, t0 = 0, time.time()
    try:
        while max_frames is None or frame_id < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            tracker.update(detect(frame), frame_id=frame_id)
            frame_id += 1
    finally:
        cap.release()
    d = pd.DataFrame(tracker.tracking_history)
    if len(d):
        d["cx"], d["cy"] = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2
        d.insert(0, "video", info["video"])
    info.update(frames_processed=frame_id, detections=len(d),
                track_ids=int(d.object_id.nunique()) if len(d) else 0,
                seconds=round(time.time() - t0, 1))
    return d, info


def track_folder(videos, weights, out, max_frames=None, device=None) -> pd.DataFrame:
    """Track every video with YOLO + ByteTrack. Videos already done are skipped."""
    import ultralytics
    from ultralytics import YOLO

    from yolo_tracker_v2 import ByteTracker

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))

    def detect(frame):
        return model(frame, verbose=False, retina_masks=True, device=device)

    log = []
    for path in map(Path, videos):
        target = out / f"{path.stem}.csv"
        if target.exists():
            print(f"skip {path.name}: {target.name} exists")
            continue
        d, info = track_video(path, detect, ByteTracker(**TRACKER_SETTINGS), max_frames)
        d.to_csv(target, index=False)
        log.append(info)
        print(f"{path.name}: {info['detections']} detections in {info['seconds']} s")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out / f"provenance_{stamp}.json").write_text(json.dumps(dict(
        weights=Path(weights).name, tracker="ByteTracker", settings=TRACKER_SETTINGS,
        max_frames=max_frames, ultralytics=ultralytics.__version__, opencv=cv2.__version__,
        python=platform.python_version(), videos=log), indent=2))
    return pd.DataFrame(log)
