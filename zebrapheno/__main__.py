"""Command line: ``python -m zebrapheno <command> --help``"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

from . import agreement, survival
from .kinematics import Arena, label_detections, well_metrics
from .selection import Rule, apply_rule, longest_tracks
from .simulate import simulate
from .stats import compare_groups

SHOW = ["metric", "mean_a", "mean_b", "hedges_g", "p_wells", "p_mixed", "p_plates", "coverage_rho"]


def _arena(a):
    return Arena(fps=a.fps, radius_px=a.radius_px, well_diameter_mm=a.well_mm,
                 min_detections=a.min_detections)


def _read_detections(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files match {pattern}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def cmd_simulate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d, w, design, truth = simulate(dict(fast=1.2, slow=0.6), plates=a.plates, seed=a.seed)
    for name, t in dict(detections=d, wells=w, design=design, truth=truth).items():
        t.to_csv(out / f"{name}.csv", index=False)
    print(f"SIMULATED data (not an experiment): {len(d):,} detections -> {out}/")


def cmd_track(a):
    from .track import track_folder
    videos = sorted(glob.glob(a.videos))
    if not videos:
        raise SystemExit(f"no videos match {a.videos}")
    track_folder(videos, a.weights, a.out, a.max_frames, a.device)


def cmd_metrics(a):
    arena = _arena(a)
    d = apply_rule(_read_detections(a.detections), Rule.parse(a.rule))
    m = well_metrics(label_detections(d, pd.read_csv(a.wells), arena), pd.read_csv(a.design),
                     arena=arena)
    m.insert(0, "rule", a.rule)
    m.to_csv(a.out, index=False)
    print(f"{int(m.analysed.sum())} of {len(m)} wells pass quality control -> {a.out}")


def cmd_compare(a):
    r = compare_groups(pd.read_csv(a.metrics), a.group, a.a, a.b, covariates=a.covariate)
    if a.out:
        r.to_csv(a.out, index=False)
    print(f"a = {r.a[0]} ({r.wells_a[0]} wells, {r.plates_a[0]} plates)   "
          f"b = {r.b[0]} ({r.wells_b[0]} wells, {r.plates_b[0]} plates)")
    print(r[[c for c in SHOW if c in r]].round(3).to_string(index=False))


def cmd_sensitivity(a):
    """The same comparison under several selection rules, so the choice is visible."""
    arena, raw = _arena(a), _read_detections(a.detections)
    wells, design, rows = pd.read_csv(a.wells), pd.read_csv(a.design), []
    sets = [(str(Rule.parse(r)), apply_rule(raw, Rule.parse(r))) for r in a.rules]
    for name, d in [*sets, ("longest tracks only", longest_tracks(raw))]:
        m = well_metrics(label_detections(d, wells, arena), design, arena=arena)
        r = compare_groups(m, a.group, a.a, a.b, covariates=a.covariate, metrics=[a.metric])
        if r.empty:
            print(f"{name}: too few wells pass quality control")
            continue
        rows.append(dict(rule=name, kept=len(d) / len(raw), wells=int(m.analysed.sum()),
                         **r.iloc[0][[c for c in SHOW[1:] if c in r]]))
    t = pd.DataFrame(rows)
    if a.out:
        t.to_csv(a.out, index=False)
    print(t.round(3).to_string(index=False))


def cmd_survival(a):
    iv = survival.intervals(pd.read_csv(a.counts))
    print(survival.survival_table(iv).round(3).to_string(index=False))
    if a.group and a.reference:
        h = survival.hazard_ratio(iv, a.group, a.reference)
        print(f"\nhazard ratio, {a.group} vs {a.reference}: {h['hr']:.2f} "
              f"(95 % CI {h['lo']:.2f} to {h['hi']:.2f}), p = {h['p']:.2g}")


def cmd_agreement(a):
    s = pd.read_csv(a.scores)[a.observers].to_numpy()
    for name, f in (("ICC(2,1)", agreement.icc2),
                    ("Krippendorff alpha", agreement.krippendorff_alpha)):
        lo, hi = agreement.bootstrap_ci(f, s)
        print(f"{name}: {f(s):.3f} (95 % CI {lo:.3f} to {hi:.3f})")


def main(argv=None):
    p = argparse.ArgumentParser(prog="zebrapheno", description=__doc__)
    sub = p.add_subparsers(required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        return s

    s = add("simulate", cmd_simulate, "make a simulated demo plate set")
    s.add_argument("--out", default="demo")
    s.add_argument("--plates", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)

    s = add("track", cmd_track, "videos -> raw detections (needs ultralytics and weights)")
    s.add_argument("videos", help="for example 'videos/*.avi'")
    s.add_argument("--weights", required=True)
    s.add_argument("--out", default="tracks")
    s.add_argument("--max-frames", type=int)
    s.add_argument("--device")

    for name, fn, help_ in (("metrics", cmd_metrics, "detections -> one row per well"),
                            ("sensitivity", cmd_sensitivity, "repeat a comparison under several rules")):
        s = add(name, fn, help_)
        s.add_argument("detections", help="CSV file or quoted pattern")
        s.add_argument("wells")
        s.add_argument("design")
        s.add_argument("--fps", type=float, default=20)
        s.add_argument("--radius-px", type=float, default=232)
        s.add_argument("--well-mm", type=float, default=35)
        s.add_argument("--min-detections", type=int, default=1500)
        if name == "metrics":
            s.add_argument("--rule", default="0.5:10", help="confidence:min frames")
            s.add_argument("--out", default="well_metrics.csv")
        else:
            s.add_argument("--rules", nargs="+", default=["0:1", "0.4:5", "0.5:10"])
            s.add_argument("--metric", default="mean_speed_mm_s")
    compare = add("compare", cmd_compare, "compare two groups at well and plate level")
    compare.add_argument("metrics")
    for s in (compare, sub.choices["sensitivity"]):
        s.add_argument("--group", default="group")
        s.add_argument("-a")
        s.add_argument("-b")
        s.add_argument("--covariate", action="append", default=[])
        s.add_argument("--out")

    s = add("survival", cmd_survival, "counts (trial, group, day, alive) -> survival, hazard ratio")
    s.add_argument("counts")
    s.add_argument("--group")
    s.add_argument("--reference")

    s = add("agreement", cmd_agreement, "observer scores -> reliability")
    s.add_argument("scores")
    s.add_argument("observers", nargs="+", help="column names")

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
