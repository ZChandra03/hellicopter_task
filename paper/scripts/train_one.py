#!/usr/bin/env python3
"""Train one network.

    python scripts/train_one.py --config configs/base.json --arch gru --objective joint --sigma 1 --seed 0

Command-line values override the config file.
"""
import argparse
import json

import _path  # noqa: F401
from helitask.train import train_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
ap.add_argument("--arch")
ap.add_argument("--objective")
ap.add_argument("--sigma", type=float)
ap.add_argument("--seed", type=int)
ap.add_argument("--epochs", type=int)
ap.add_argument("--out-root")
ap.add_argument("--device")
ap.add_argument("--pre-task", choices=["lastev", "lowh"])
ap.add_argument("--pre-epochs", type=float)
a = ap.parse_args()
cfg = json.load(open(a.config)) if a.config else {}
cfg = cfg.get("train", cfg)
for k in ("arch", "objective", "sigma", "seed", "epochs"):
    if getattr(a, k) is not None:
        cfg[k] = getattr(a, k)
if a.pre_task:
    cfg["pre_task"], cfg["pre_epochs"] = a.pre_task, a.pre_epochs
if a.out_root:
    cfg["out_root"] = a.out_root
print(train_run(cfg, device=a.device))
