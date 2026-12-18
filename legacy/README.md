# Version 1 scripts

Kept so that earlier work can be traced. Do not use them for new analyses.

| Script | Why it was replaced |
|---|---|
| `score_larvae1.py` | Scores single tracks as if each were one animal; the weights come with no validation |
| `analyze_wells.py` | Uses one longest track per well on a fixed grid, and does not correct for jitter |
| `pub_figures.py`, `spatial_density.py` | Plot individual tracks or detections as if they were independent animals |
| `survival_analysis.py` | Treats interval-counted deaths as exact dates; see `zebrapheno/survival.py` |
