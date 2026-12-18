# Zebrafish Behavioral Phenotyping

**From plate videos to well-level locomotion statistics for zebrafish larvae, without hiding the steps that change the answer.**

[![tests](https://github.com/AGW23rd/zebrafish-behavioral-phenotyping/actions/workflows/tests.yml/badge.svg)](https://github.com/AGW23rd/zebrafish-behavioral-phenotyping/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## What it does

| Step | Command or file | Output |
|---|---|---|
| Detect and track larvae (YOLO + ByteTrack, SORT, OC-SORT or UKF) | `zebrapheno track`, `yolo_tracker_v2.py` | every detection, unfiltered, plus a settings log |
| Select detections by a stated rule | `--rule 0.5:10` | confidence floor and minimum track length |
| Correct jitter and measure movement | `zebrapheno metrics` | one row per well: speed, bouts, stopping, thigmotaxis |
| Compare groups with the plate as the replicate | `zebrapheno compare` | effect size and three p-values, weakest to strictest |
| Check whether the selection rule drives the result | `zebrapheno sensitivity` | the same comparison under several rules |
| Survival from count sheets | `zebrapheno survival` | survival with 95 % CI, hazard ratio |
| Agreement between embryo scorers | `zebrapheno agreement` | ICC(2,1), Krippendorff's alpha |
| Benchmark trackers on simulated motion | `benchmark_tracker.py` | HOTA, IDF1, MOTA |

## Try it in one minute

No videos or model needed. The demo data are simulated.

```bash
git clone https://github.com/AGW23rd/zebrafish-behavioral-phenotyping.git
cd zebrafish-behavioral-phenotyping
pip install -e .

python -m zebrapheno simulate --out demo
python -m zebrapheno metrics demo/detections.csv demo/wells.csv demo/design.csv --min-detections 300
python -m zebrapheno compare well_metrics.csv
python -m zebrapheno sensitivity demo/detections.csv demo/wells.csv demo/design.csv --min-detections 300
```

## Use it on your own videos

```bash
pip install -e ".[track]"
python -m zebrapheno track "videos/*.avi" --weights your_model.pt --out tracks
python -m zebrapheno metrics "tracks/*.csv" wells.csv design.csv --rule 0.5:10 --fps 20 --radius-px 232 --well-mm 35
python -m zebrapheno compare well_metrics.csv -a treated -b control
```

Model weights are not included. You supply two small tables:

- `wells.csv`: `video, well, cx, cy`, the centre of each well in pixels
- `design.csv`: `video, group`, plus anything else known per plate, such as age (`--covariate age_dpf`)

Set `--fps`, `--radius-px` and `--well-mm` for your own camera and plate. The jitter threshold and bout threshold are fields of `Arena` in [`zebrapheno/kinematics.py`](zebrapheno/kinematics.py); measure them on a still larva from your own rig.

To use the tracker directly:

```python
from yolo_tracker_v2 import create_tracker

tracker = create_tracker("bytetrack", dict(max_age=60, min_hits=3, iou_threshold=0.3))
for i, frame in enumerate(frames):
    tracks = tracker.update(model(frame), frame_id=i)
```

## Five rules built into the code

1. **Raw output is never overwritten.** Selection is a separate, reported step.
2. **Track IDs are not animals.** A lost larva returns with a new ID, so the well is the unit that gets measured.
3. **Wells on one plate are not independent.** `compare` always shows the plate-level test beside the well-level one.
4. **Jitter is not swimming.** Steps below the noise of a still larva's bounding box count as zero.
5. **No speed means no vote.** Frames where speed cannot be computed are left out of the stop fraction, not counted as movement.

## What it cannot tell you

- Anything about an individual larva when several share a well.
- Exact swimming speed. Motion blur hides the fastest frames, so compare groups filmed the same way.
- Fine bout kinematics at 20 frames per second, where one bout lasts only a few frames.

## What changed in version 2

Version 1 scored larvae with a weighted composite of seven metrics computed per track. No validation of those weights is available here, and the score is **not** the embryo quality score used for survival. The version 1 scripts are kept in [`legacy/`](legacy/) for the record and should not be used for new analyses.

## Data

The experimental data are not in this repository and no results are reported here. Please contact the authors.

## Citation

```bibtex
@software{zebrafish_behavioral_phenotyping,
  title  = {Zebrafish Behavioral Phenotyping},
  author = {Watts, Andrew Gift and Liao, Bo-Kai},
  year   = {2026},
  version = {2.0.0},
  url    = {https://github.com/AGW23rd/zebrafish-behavioral-phenotyping}
}
```

## People and license

[Andrew Gift Watts](https://github.com/AGW23rd), supervised by [Prof. Bo-Kai Liao](https://github.com/LBK888). MIT License, see [LICENSE](LICENSE).
