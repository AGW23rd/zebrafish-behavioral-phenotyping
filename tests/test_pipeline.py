import cv2
import numpy as np
import pandas as pd

from yolo_tracker_v2 import create_tracker
from zebrapheno.__main__ import main
from zebrapheno.track import TRACKER_SETTINGS, track_video


def test_track_video_keeps_every_detection(tmp_path):
    path = str(tmp_path / "dots.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 240))
    for t in range(40):
        frame = np.zeros((240, 320, 3), np.uint8)
        cv2.circle(frame, (40 + 3 * t, 80), 8, (255, 255, 255), -1)
        cv2.circle(frame, (250, 180), 8, (255, 255, 255), -1)
        out.write(frame)
    out.release()

    def detect(frame):
        mask = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) > 127).astype(np.uint8)
        _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
        return [dict(bbox=[x, y, x + w, y + h], class_id=0, confidence=0.9)
                for x, y, w, h, area in boxes[1:] if area > 20]

    d, info = track_video(path, detect, create_tracker("bytetrack", TRACKER_SETTINGS))
    assert info["frames_processed"] == 40
    assert info["track_ids"] == 2
    assert len(d) >= 2 * (40 - TRACKER_SETTINGS["min_hits"])
    moving = d.groupby("object_id").cx.agg(np.ptp)
    assert sorted(moving > 50) == [False, True]


def test_command_line_end_to_end(tmp_path, capsys):
    o = tmp_path / "demo"
    main(["simulate", "--out", str(o), "--plates", "3"])
    files = [str(o / f"{n}.csv") for n in ("detections", "wells", "design")]
    main(["metrics", *files, "--min-detections", "300", "--out", str(o / "m.csv")])
    main(["compare", str(o / "m.csv")])
    main(["sensitivity", *files, "--min-detections", "300", "--out", str(o / "s.csv")])
    assert "SIMULATED" in capsys.readouterr().out
    assert len(pd.read_csv(o / "s.csv")) == 4
