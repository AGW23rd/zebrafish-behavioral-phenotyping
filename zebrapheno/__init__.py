"""zebrapheno: from raw tracker output to honest, well-level locomotion statistics."""
from .kinematics import Arena, label_detections, well_metrics
from .selection import Rule, apply_rule, longest_tracks
from .stats import compare_groups, hedges_g

__version__ = "2.0.0"
__all__ = ["Arena", "label_detections", "well_metrics", "Rule", "apply_rule",
           "longest_tracks", "compare_groups", "hedges_g", "__version__"]
