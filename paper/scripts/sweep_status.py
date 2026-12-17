#!/usr/bin/env python3
"""Progress of a sweep: finished runs per (sigma, arch, objective), plus the log tail.

    python scripts/sweep_status.py --config configs/sweep_main.json
"""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import _path  # noqa: F401
from helitask.train import DEFAULTS, run_dir_for

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "sweep_main.json"))
a = ap.parse_args()
sweep = json.loads(Path(a.config).read_text())
g = sweep["grid"]
c, tot = Counter(), Counter()
for s, k, ar, o in itertools.product(g["sigma"], g["seed"], g["arch"], g["objective"]):
    key = (s, ar, o)
    tot[key] += 1
    c[key] += (run_dir_for({**DEFAULTS, **sweep["train"], "sigma": s, "seed": k, "arch": ar, "objective": o}) / "done.json").exists()
print(f"done {sum(c.values())}/{sum(tot.values())}")
for key in sorted(tot):
    print(f"  sigma {key[0]:.0f} {key[1]:5s} {key[2]:13s} {c[key]:2d}/{tot[key]}")
log = Path(__file__).resolve().parents[1] / "results" / "sweep_logs" / "sweep.log"
if log.exists():
    print("--- last log lines ---")
    print("".join(log.read_text(encoding="utf-8").splitlines(keepends=True)[-5:]))
