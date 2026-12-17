#!/usr/bin/env python3
"""Compute per-checkpoint features (helitask.features) for finished runs.

Writes, per run dir: features.csv (one row per checkpoint, merged with the
manifest) and outputs_val.npz (final report / hazard logits per checkpoint,
float16). Skips runs whose features.csv exists (use --force to redo).

    python scripts/extract_features.py --sigma 1 [--arch gru] [--objective joint]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # avoid BLAS thread oversubscription (10x slower otherwise)
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import _path  # noqa: F401
from helitask.data import load_split, sigma_key
from helitask.evaluation import EvalSet
from helitask.features import FeatureContext, checkpoint_features
from helitask.models import TwoHeadRNN

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--objective", nargs="*", default=["joint", "lastev_joint", "report", "hazard"])
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1] / "results" / "runs"))
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
es = EvalSet(load_split(a.sigma, "val"), dev)
ctx = FeatureContext(es)
root = Path(a.root) / sigma_key(a.sigma)
runs = sorted(d for ar in a.arch for o in a.objective for d in (root / ar / o).glob("seed_*")
              if (d / "done.json").exists())
for d in runs:
    if (d / "features.csv").exists() and not a.force:
        continue
    lock = d / "features.lock"
    try:  # several extractors may run in parallel; one run per process
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        continue
    t0 = time.time()
    cfg = json.loads((d / "config.json").read_text())
    man = pd.read_csv(d / "manifest.csv")
    model = TwoHeadRNN(cfg["arch"], cfg["n_input"], cfg["n_rnn"]).to(dev)
    rows, Z, ZH = [], [], []
    for r in man.itertuples():
        model.load_state_dict(torch.load(d / r.file, map_location=dev))
        f, z, zh = checkpoint_features(model, ctx)
        rows.append({"step": r.step, **f})
        Z.append(z)
        ZH.append(zh)
    feats = man.merge(pd.DataFrame(rows), on="step")
    tmp = d / f"features.{os.getpid()}.tmp"
    feats.to_csv(tmp, index=False)
    np.savez_compressed(d / "outputs_val.npz", step=man.step.to_numpy(),
                        rep_logit=np.stack(Z).astype(np.float16), haz_logit=np.stack(ZH).astype(np.float16))
    os.replace(tmp, d / "features.csv")
    lock.unlink()
    print(f"{d.relative_to(root)}: {len(rows)} ckpts in {time.time() - t0:.0f}s", flush=True)
