#!/usr/bin/env python3
"""Resumable sweep runner. Each run is a separate subprocess (scripts/train_one.py);
runs whose ``done.json`` exists are skipped, so the sweep can be killed and
restarted at any time. Order: sigma (outer), seed, arch, objective.

    python scripts/run_sweep.py --config configs/sweep_main.json [--workers 3] [--dry-run]

Logs: results/sweep_logs/sweep.log (one line per run start/finish) and
results/sweep_logs/runs/<sigma>_<arch>_<objective>_seed<k>.log
"""
import argparse
import itertools
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import _path  # noqa: F401
from helitask.train import DEFAULTS, run_dir_for

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--workers", type=int)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
sweep = json.loads(Path(a.config).read_text())
workers = a.workers or sweep.get("workers", 1)
g = sweep["grid"]
runs = [dict(sigma=s, seed=k, arch=ar, objective=o)
        for s, k, ar, o in itertools.product(g["sigma"], g["seed"], g["arch"], g["objective"])]
todo = [r for r in runs if not (run_dir_for({**DEFAULTS, **sweep["train"], **r}) / "done.json").exists()]

log_dir = PAPER / "results" / "sweep_logs"
(log_dir / "runs").mkdir(parents=True, exist_ok=True)
lock = threading.Lock()


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with lock:
        print(line, flush=True)
        with open(log_dir / "sweep.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")


log(f"sweep {a.config}: {len(runs)} runs, {len(runs) - len(todo)} already done, {len(todo)} to do, {workers} workers")
if a.dry_run:
    for r in todo[:10]:
        print(r)
    sys.exit(0)

t_start = time.time()
n_done = 0


def go(r):
    global n_done
    name = f"sigma_{int(r['sigma'])}_{r['arch']}_{r['objective']}_seed{r['seed']}"
    cmd = [sys.executable, str(HERE / "train_one.py"), "--config", str(Path(a.config).resolve()),
           "--arch", r["arch"], "--objective", r["objective"], "--sigma", str(r["sigma"]), "--seed", str(r["seed"])]
    t0 = time.time()
    with open(log_dir / "runs" / f"{name}.log", "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=PAPER)
    with lock:
        n_done += 1
        k = n_done
    el = time.time() - t_start
    eta = el / k * (len(todo) - k)
    log(f"{'OK  ' if rc == 0 else 'FAIL'} {name} {time.time() - t0:.0f}s  [{k}/{len(todo)}] eta {eta / 3600:.2f}h")


with ThreadPoolExecutor(workers) as ex:
    list(ex.map(go, todo))
log(f"sweep finished in {(time.time() - t_start) / 3600:.2f}h")
