#!/usr/bin/env python3
"""Latent-circuit fits (helitask.distill.latent_circuit_fit) at chosen training stages.

Stages per run (from the transition table): heuristic (1 epoch before t20 of
hazard-head accuracy, >= epoch 1; report-only: of prior weight; else epoch 3),
transition (t50 of that metric), and final. For each stage and k, a k-unit GRU
is fitted to the teacher's top-k PC trajectories on the training trials and
evaluated on the validation trials.

Writes results/circuits/<sigma>/latent_circuits.csv (appends; skips done rows).

    python scripts/fit_latent_circuits.py --sigma 1 --objective joint --seeds 0 1 2 3 4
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
from helitask.data import encode_inputs, evidence_step_indices, load_split, sigma_key  # noqa: E402
from helitask.distill import embedded_circuit_fit, latent_circuit_fit  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--objective", nargs="*", default=["joint"])
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--ks", nargs="*", type=int, default=[1, 2, 3, 4, 6])
ap.add_argument("--stages", nargs="*", default=["heuristic", "transition", "final"])
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--out-weight", type=float, default=1.0)
ap.add_argument("--tag", default="")
ap.add_argument("--method", choices=["pc", "embedded"], default="pc",
                help="pc: fit fixed top-k PCs; embedded: learn the k-dim embedding with an output loss")
a = ap.parse_args()
torch.set_num_threads(1)
dev = torch.device("cuda")
sk = sigma_key(a.sigma)
root = PAPER / "results" / "runs" / sk
out_dir = PAPER / "results" / "circuits" / sk
out_dir.mkdir(parents=True, exist_ok=True)
out_csv = out_dir / ("latent_circuits.csv" if a.method == "pc" else f"embedded_circuits{a.tag}.csv")
done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["arch", "objective", "seed", "stage", "k"])
done_keys = {tuple(r) for r in done[["arch", "objective", "seed", "stage", "k"]].astype(str).itertuples(index=False)}
tt = pd.read_csv(PAPER / "results" / "transitions" / sk / "transition_times.csv")
x_tr = encode_inputs(load_split(a.sigma, "train").evidence).to(dev)
x_va = encode_inputs(load_split(a.sigma, "val").evidence).to(dev)
EV_IDX = evidence_step_indices()


@torch.no_grad()
def states(model, x):
    out = []
    for i in range(0, len(x), 250):
        xb = x[i:i + 250]
        out.append(model.run_states(xb) if model.arch == "lstm" else model(xb)[2])
    return torch.cat(out)


for arch in a.arch:
    for obj in a.objective:
        for seed in a.seeds:
            d = root / arch / obj / f"seed_{seed}"
            if not (d / "done.json").exists():
                continue
            cfg = json.loads((d / "config.json").read_text())
            man = pd.read_csv(d / "manifest.csv")
            anchor = "prior_weight" if obj == "report" else "acc_predict"
            q = tt.query("arch==@arch and objective==@obj and seed==@seed and metric==@anchor")
            t20 = q.t20.iloc[0] if len(q) else np.nan
            t50 = q.t50.iloc[0] if len(q) else np.nan
            ep = {"heuristic": max(1.0, t20 - 1) if np.isfinite(t20) else 3.0,
                  "transition": t50 if np.isfinite(t50) else np.nan,
                  "final": float(man.epoch.max())}
            model = TwoHeadRNN(arch, cfg["n_input"], cfg["n_rnn"]).to(dev).eval()
            for p_ in model.parameters():
                p_.requires_grad_(False)
            for stage in a.stages:
                if not np.isfinite(ep[stage]):
                    continue
                todo = [k for k in a.ks if (arch, obj, str(seed), stage, str(k)) not in done_keys]
                if not todo:
                    continue
                i = (man.epoch - ep[stage]).abs().idxmin()
                model.load_state_dict(torch.load(d / man.file[i], map_location=dev))
                S_tr, S_va = states(model, x_tr), states(model, x_va)
                mu, _, V = ss.pca_fit(S_tr.cpu().numpy())
                mu = torch.tensor(mu, dtype=torch.float32, device=dev)
                V = torch.tensor(V, dtype=torch.float32, device=dev)
                for k in todo:
                    t0 = time.time()
                    if a.method == "pc":
                        r = latent_circuit_fit(S_tr, S_va, x_tr, x_va, mu, V, model, k, steps=a.steps)
                    else:
                        r = embedded_circuit_fit(S_tr, S_va, x_tr, x_va, mu, V, model, k, EV_IDX, steps=a.steps,
                                                 out_weight=a.out_weight)
                    row = {"arch": arch, "objective": obj, "seed": seed, "stage": stage,
                           "epoch": float(man.epoch[i]), **r, "secs": time.time() - t0}
                    pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
                    print(row, flush=True)
                del S_tr, S_va
                torch.cuda.empty_cache()
