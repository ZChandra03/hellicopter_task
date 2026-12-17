#!/usr/bin/env python3
"""Slow-mode (Jacobian) analysis over training (helitask.dynamics.slow_modes).

Checkpoints: every epoch 0..15, then every 2 epochs. At each, 200 empirical
states right after evidence items 6..19 are linearised under the null map and
the zero-evidence cycle map. The slowest eigenvectors are compared with the
report readout and with ridge decoders of Bayes hazard and belief.

Writes dynamics.csv into each run dir.

    python scripts/extract_dynamics.py --sigma 1 --objective joint --seeds 0 1 2 3 4
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import _path  # noqa: F401,E402
from helitask import statespace as ss  # noqa: E402
from helitask.data import load_split, sigma_key  # noqa: E402
from helitask.dynamics import slow_modes  # noqa: E402
from helitask.evaluation import EvalSet  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--objective", nargs="*", default=["joint"])
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)
dev = torch.device("cuda")
es = EvalSet(load_split(a.sigma, "val"), dev)
b = es.bayes
idx = es.ev_idx
rng = np.random.default_rng(0)
tr_i = rng.choice(len(es.x), 200)
k_i = rng.integers(5, 19, 200)
root = Path(__file__).resolve().parents[1] / "results" / "runs" / sigma_key(a.sigma)


def ridge_dir(X, y, lam=1e-1):
    Xc = X - X.mean(0)
    return np.linalg.solve(Xc.T @ Xc + lam * len(X) * Xc.var(0).mean() * np.eye(X.shape[1]), Xc.T @ (y - y.mean()))


for arch in a.arch:
    for obj in a.objective:
        for seed in a.seeds:
            d = root / arch / obj / f"seed_{seed}"
            if not (d / "done.json").exists() or ((d / "dynamics.csv").exists() and not a.force):
                continue
            lock = d / "dynamics.lock"
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
            t0 = time.time()
            cfg = json.loads((d / "config.json").read_text())
            man = pd.read_csv(d / "manifest.csv")
            want = list(range(0, 16)) + list(range(17, int(man.epoch.max()) + 1, 2))
            steps = sorted({int(man.step.iloc[(man.epoch - w).abs().idxmin()]) for w in want})
            model = TwoHeadRNN(arch, cfg["n_input"], cfg["n_rnn"]).to(dev)
            for p in model.parameters():
                p.requires_grad_(False)
            rows = []
            for st in steps:
                model.load_state_dict(torch.load(d / f"ckpt/step_{st:06d}.pt", map_location=dev))
                S = ss.full_states(model, es)
                X = S[:, idx].reshape(-1, S.shape[-1]).astype(np.float64)
                wr = np.zeros(S.shape[-1])
                wr[: cfg["n_rnn"]] = model.rep_head.weight[0].cpu().numpy()
                dirs = {"haz": ridge_dir(X, b["hazard_mean"].reshape(-1)),
                        "belief": ridge_dir(X, np.clip(b["log_odds"], -8, 8).reshape(-1)), "rep": wr}
                St = torch.tensor(S[tr_i, idx[k_i]], device=dev)
                o = slow_modes(model, St, directions=dirs)
                rows.append({"step": st, "epoch": st / cfg["steps_per_epoch"], **o})
            pd.DataFrame(rows).to_csv(d / "dynamics.csv", index=False)
            lock.unlink()
            print(f"{arch}/{obj}/seed_{seed}: {len(rows)} ckpts in {time.time() - t0:.0f}s", flush=True)
