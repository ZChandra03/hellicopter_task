"""Config-driven training of one network with a fine-grained checkpoint schedule.

Run directory layout (``run_dir``)::

    config.json      resolved config
    manifest.csv     one row per checkpoint: step, epoch, file, train loss,
                     and validation metrics (see evaluation.evaluate)
    ckpt/step_XXXXXX.pt   state_dicts (fp32)
    done.json        written last; its presence marks a finished run

Training mirrors (except the default length, 30 epochs instead of 10) ``models/models_n5/train_nets.py``: Adam (lr 3e-4), batch
25, grad-norm clip 1.0, constant learning rate. Each epoch visits the 20
training CSVs in a seeded random order and shuffles trials within a CSV, so
batches never mix CSVs. Because the LR is constant, the first E epochs of a
longer run are identical to an E-epoch run.

Seeding: ``torch.manual_seed(seed)`` before model construction, so for a given
(arch, seed) every objective starts from the *same* initial weights and sees
the same batch order (paired comparisons across objectives).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import encode_inputs, load_split, sigma_key
from .evaluation import EvalSet, baseline_metrics, evaluate
from .models import TwoHeadRNN, count_params
from .objectives import OBJECTIVES, nextev_loss, objective_loss

DEFAULTS = {
    "arch": "gru",
    "objective": "joint",
    "sigma": 1.0,
    "seed": 0,
    "n_rnn": 128,
    "n_input": 2,
    "n_null": 4,
    "lr": 3e-4,
    "batch_size": 25,
    "epochs": 30,
    "grad_clip": 1.0,
    "n_train_csvs": 20,
    "ckpt_per_epoch": 10,      # evenly spaced checkpoints per epoch during the dense window
    "ckpt_dense_epochs": 15,   # dense window = epochs [0, ckpt_dense_epochs)
    "ckpt_per_epoch_late": 2,  # checkpoints per epoch after the dense window
    "ckpt_n_log": 30,          # extra log-spaced checkpoints from step 1
    "variants_dir": None,      # None -> variants/variants_current
    "out_root": None,          # None -> paper/results/runs
    "pre_task": None,          # None | "lastev" | "lowh": hazard-blind pre-training before the main objective
    "pre_epochs": 0,           # length of pre-training, in full-data epochs (steps_per_epoch steps each)
}

PRE_LOWH_MAX = 0.2             # "lowh" pre-training uses only trials with true hazard below this


def run_dir_for(cfg: dict) -> Path:
    root = Path(cfg["out_root"]) if cfg.get("out_root") else Path(__file__).resolve().parents[2] / "results" / "runs"
    obj = cfg["objective"]
    if cfg.get("pre_task") and cfg.get("pre_epochs", 0) > 0:
        obj = f"{obj}_pre-{cfg['pre_task']}{float(cfg['pre_epochs']):g}"
    return root / sigma_key(cfg["sigma"]) / cfg["arch"] / obj / f"seed_{cfg['seed']}"


def checkpoint_steps(total_steps: int, steps_per_epoch: int, per_epoch: int, n_log: int,
                     dense_epochs: int | None = None, per_epoch_late: int | None = None) -> list[int]:
    steps = {0, total_steps}
    for e in range(total_steps // steps_per_epoch + 1):
        n_e = per_epoch if (dense_epochs is None or e < dense_epochs) else (per_epoch_late or 1)
        for j in range(n_e):
            s = e * steps_per_epoch + round(j * steps_per_epoch / n_e)
            if s <= total_steps:
                steps.add(s)
    if n_log > 0:
        steps.update(int(round(v)) for v in np.logspace(0, math.log10(total_steps), n_log))
    return sorted(steps)


def train_run(cfg_in: dict, device: str | None = None, verbose: bool = True) -> Path:
    cfg = {**DEFAULTS, **cfg_in}
    if cfg["objective"] not in OBJECTIVES:
        raise ValueError(f"unknown objective {cfg['objective']}")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = run_dir_for(cfg)
    if (run_dir / "done.json").exists():
        if verbose:
            print(f"[skip] {run_dir} already done")
        return run_dir
    if run_dir.exists():  # stale partial output of an interrupted run of this pipeline
        shutil.rmtree(run_dir)
    (run_dir / "ckpt").mkdir(parents=True)

    # ---------------------------------------------------------------- data
    train = load_split(cfg["sigma"], "train", cfg["variants_dir"])
    val = load_split(cfg["sigma"], "val", cfg["variants_dir"])
    keep = train.file_idx < cfg["n_train_csvs"]
    train = train.subset(keep)
    x_tr = encode_inputs(train.evidence, cfg["n_null"]).to(dev)
    y_rep = torch.as_tensor((train.true_report + 1) / 2, dtype=torch.float32, device=dev)
    y_lastev = torch.as_tensor((np.where(train.evidence[:, -1] >= 0, 1, -1) + 1) / 2,
                               dtype=torch.float32, device=dev)
    y_haz = torch.as_tensor((train.true_predict + 1) / 2, dtype=torch.float32, device=dev)
    csv_rows = [np.flatnonzero(train.file_idx == k) for k in range(cfg["n_train_csvs"])]
    bs = cfg["batch_size"]
    steps_per_epoch = sum(len(r) // bs for r in csv_rows)
    total = steps_per_epoch * cfg["epochs"]
    ckpts = checkpoint_steps(total, steps_per_epoch, cfg["ckpt_per_epoch"], cfg["ckpt_n_log"],
                             cfg["ckpt_dense_epochs"], cfg["ckpt_per_epoch_late"])
    es = EvalSet(val, dev, cfg["n_null"])
    ev_idx = torch.as_tensor(es.ev_idx, device=dev)

    # --------------------------------------------------------------- model
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = TwoHeadRNN(cfg["arch"], cfg["n_input"], cfg["n_rnn"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])

    cfg_out = {**cfg, "steps_per_epoch": steps_per_epoch, "total_steps": total,
               "n_params": count_params(model), "device": str(dev),
               "torch": torch.__version__, "checkpoint_steps": ckpts}
    (run_dir / "config.json").write_text(json.dumps(cfg_out, indent=2))
    (run_dir / "baselines_val.json").write_text(json.dumps(baseline_metrics(es), indent=2))

    rows: list[dict] = []
    ckpt_set = set(ckpts)
    run_loss, run_n = 0.0, 0
    t0 = time.time()

    def save_ckpt(step: int):
        nonlocal run_loss, run_n
        fname = f"ckpt/step_{step:06d}.pt"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, run_dir / fname)
        row = {"step": step, "epoch": step / steps_per_epoch, "file": fname,
               "train_loss": float(run_loss) / run_n if run_n else float("nan"),
               "wall_s": time.time() - t0}
        row.update(evaluate(model, es))
        rows.append(row)
        run_loss, run_n = 0.0, 0
        if verbose and (step % steps_per_epoch == 0):
            print(f"[{run_dir.relative_to(run_dir.parents[3])}] ep {row['epoch']:5.2f} step {step:5d} "
                  f"train {row['train_loss']:.4f} rep {row['acc_report']:.3f} pred {row['acc_predict']:.3f} "
                  f"lastev {row['agree_lastev']:.3f} conflict {row['acc_report_conflict']:.3f} "
                  f"({row['wall_s']:.0f}s)", flush=True)

    # ------------------------------------------------ optional hazard-blind pre-training
    # Report-only training on a hazard-blind task, then a fresh optimiser for the main
    # objective. Checkpoint 0 of the run is the pre-trained network.
    if cfg.get("pre_task") and cfg.get("pre_epochs", 0) > 0:
        model.train()
        if cfg["pre_task"] == "lastev":
            pool, y_pre = np.arange(len(train)), y_lastev          # report sign(e_K) on all trials
        elif cfg["pre_task"] == "lowh":
            pool, y_pre = np.flatnonzero(train.true_hazard < PRE_LOWH_MAX), y_rep   # true state, stable trials
        else:
            raise ValueError(f"unknown pre_task {cfg['pre_task']}")
        for _ in range(int(cfg["pre_epochs"] * steps_per_epoch)):
            bidx = torch.as_tensor(rng.choice(pool, bs, replace=False), device=dev)
            rep, _, _ = model(x_tr[bidx])
            loss = nn.functional.binary_cross_entropy_with_logits(rep[:, -1], y_pre[bidx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    step = 0
    model.train()
    save_ckpt(0)
    for epoch in range(cfg["epochs"]):
        for k in rng.permutation(cfg["n_train_csvs"]):
            rows_k = csv_rows[k][torch.randperm(len(csv_rows[k]), generator=gen).numpy()]
            for b in range(len(rows_k) // bs):
                idx = torch.as_tensor(rows_k[b * bs:(b + 1) * bs], device=dev)
                rep, haz, _ = model(x_tr[idx])
                if cfg["objective"] in ("nextev", "nextpred"):
                    pos = ev_idx[:-1] if cfg["objective"] == "nextev" else ev_idx[1:] - 1
                    loss = nextev_loss(rep[:, pos], x_tr[idx][:, ev_idx[1:], 0], cfg["sigma"])
                else:
                    loss = objective_loss(cfg["objective"], rep[:, -1], haz,
                                          y_rep[idx], y_lastev[idx], y_haz[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                opt.step()
                step += 1
                run_loss = run_loss + loss.detach()
                run_n += 1
                if step in ckpt_set:
                    save_ckpt(step)

    import pandas as pd
    pd.DataFrame(rows).to_csv(run_dir / "manifest.csv", index=False)
    (run_dir / "done.json").write_text(json.dumps({
        "final_step": step, "n_checkpoints": len(rows), "wall_s": time.time() - t0,
        "final": {k: v for k, v in rows[-1].items() if k != "file"},
    }, indent=2))
    return run_dir
