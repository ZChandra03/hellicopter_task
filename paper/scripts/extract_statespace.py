#!/usr/bin/env python3
"""State-space features over training for finished runs (helitask.statespace).

Checkpoints: epochs 0, 0.5, 1, 1.5, ..., 15 and then every 2 epochs to the end.
Per checkpoint: PCA spectrum/PR of full states (all timesteps), held-out
reconstruction (k=1..6), decoding of Bayes log-odds / hazard mean / last
evidence / prior from top-k PCs of the final state, functional dimension
(confined rollouts), hazard gating, and similarity to two reference
checkpoints (epoch 3 = heuristic stage, final): principal angles of the
top-3 subspaces, linear CKA of final states, and the fraction of state
variance outside the epoch-3 top-2 plane.

Writes statespace.csv into each run dir. Skips runs that already have it.

    python scripts/extract_statespace.py --sigma 1 [--arch gru] [--objective joint] [--seeds 0 1 2]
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
from helitask.evaluation import EvalSet  # noqa: E402
from helitask.features import FeatureContext  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--objective", nargs="*", default=["joint", "lastev_joint", "report", "hazard"])
ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1] / "results" / "runs"))
ap.add_argument("--ref-epoch", type=float, default=3.0)
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
es = EvalSet(load_split(a.sigma, "val"), dev)
ctx = FeatureContext(es)
targets = {"logodds": ctx.logodds, "hmean": ctx.hmean, "lastev": ctx.lastev, "prior": ctx.prior}
root = Path(a.root) / sigma_key(a.sigma)


def select_steps(man: pd.DataFrame, spe: int) -> list[int]:
    want = list(np.arange(0, 15.01, 0.5)) + list(np.arange(17, man.epoch.max() + 0.01, 2))
    want.append(man.epoch.max())
    steps = sorted({int(man.step.iloc[(man.epoch - w).abs().idxmin()]) for w in want})
    return steps


@torch.no_grad()
def analyse(model):
    S = ss.full_states(model, es)                  # (N, T, D)
    mu, ev, V = ss.pca_fit(S)
    outs = [model(es.x[i:i + 250]) for i in range(0, len(es.x), 250)]
    rep = torch.cat([o[0][:, -1] for o in outs]).cpu().numpy()
    haz = torch.cat([o[1] for o in outs]).cpu().numpy()
    out = {"pr_full": ss.participation_ratio(ev)}
    for i in range(6):
        out[f"vf_{i + 1}"] = float(ev[i] / ev.sum())
    out.update(ss.heldout_recon(S[:, ::5]))
    out.update(ss.decode_k(S[:, -1].astype(np.float64), targets, ctx.folds, mu, V))
    out.update(ss.functional_dimension(model, es, mu, V, rep, haz))
    out.update(ss.gating(model, es))
    return out, S, mu, V


runs = sorted(d for ar in a.arch for o in a.objective for k in a.seeds
              for d in [root / ar / o / f"seed_{k}"] if (d / "done.json").exists())
for d in runs:
    if (d / "statespace.csv").exists() and not a.force:
        continue
    lock = d / "statespace.lock"
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        continue
    t0 = time.time()
    cfg = json.loads((d / "config.json").read_text())
    man = pd.read_csv(d / "manifest.csv")
    steps = select_steps(man, cfg["steps_per_epoch"])
    model = TwoHeadRNN(cfg["arch"], cfg["n_input"], cfg["n_rnn"]).to(dev)

    def load(step):
        model.load_state_dict(torch.load(d / f"ckpt/step_{step:06d}.pt", map_location=dev))

    # reference subspaces
    ref_step = int(man.step.iloc[(man.epoch - a.ref_epoch).abs().idxmin()])
    load(ref_step)
    _, S_ref, mu_ref, V_ref = analyse(model)
    load(int(man.step.iloc[-1]))
    _, S_fin, mu_fin, V_fin = analyse(model)
    rows = []
    for st in steps:
        load(st)
        o, S, mu, V = analyse(model)
        Z = S.reshape(-1, S.shape[-1]).astype(np.float64)
        Zc = Z - mu_ref
        in_plane = (Zc @ V_ref[:, :2])
        o["var_outside_ref2"] = float(1 - (in_plane ** 2).sum() / (Zc ** 2).sum())
        o["angles_ref3_mean"] = float(ss.principal_angles(V[:, :3], V_ref[:, :3]).mean())
        o["angles_fin3_mean"] = float(ss.principal_angles(V[:, :3], V_fin[:, :3]).mean())
        o["angle_fin3_max"] = float(ss.principal_angles(V[:, :3], V_fin[:, :3]).max())
        o["cka_ref_final_state"] = ss.linear_cka(S[:, -1].astype(np.float64), S_ref[:, -1].astype(np.float64))
        o["cka_fin_final_state"] = ss.linear_cka(S[:, -1].astype(np.float64), S_fin[:, -1].astype(np.float64))
        rows.append({"step": st, "epoch": st / cfg["steps_per_epoch"], **o})
    tmp = d / f"statespace.{os.getpid()}.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, d / "statespace.csv")
    lock.unlink()
    print(f"{d.relative_to(root)}: {len(rows)} ckpts in {time.time() - t0:.0f}s", flush=True)
