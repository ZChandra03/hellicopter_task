#!/usr/bin/env python3
"""Sanity check of a trained run against the prior-work signature.

For every checkpoint (or a subset) computes, on the sigma's validation set:
predict accuracy, report accuracy, conflict-trial report accuracy, agreement
with last evidence, and the participation ratio (PR) of hidden states at
evidence timesteps ("all_evidence") and at the final item ("final_evidence").

    python scripts/sanity_check.py --run results/runs/sigma_1/gru/joint/seed_0
    python scripts/sanity_check.py --legacy ../models/models_n5/bce_both/sigma_1/seed_0   # prior-work checkpoints

Writes ``sanity_metrics.csv`` into the run dir (or --out) and prints a summary
at whole epochs.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import _path  # noqa: F401
from helitask.data import load_split
from helitask.evaluation import EvalSet, evaluate, hidden_at_evidence, participation_ratio
from helitask.models import TwoHeadRNN

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--run")
g.add_argument("--legacy", help="a models_n5-style seed dir with checkpoint_epXXX.pt files")
ap.add_argument("--sigma", type=float, default=1.0, help="only for --legacy")
ap.add_argument("--arch", default="gru", help="only for --legacy")
ap.add_argument("--out")
ap.add_argument("--every", type=int, default=1, help="use every n-th checkpoint")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def legacy_to_new(sd):
    out = {}
    for k, v in sd.items():
        k = re.sub(r"^rnn\.(gru|rnn|lstm)\.", "rnn.", k)
        k = k.replace("loc_head", "rep_head")
        out[k] = v
    return out


if a.run:
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    man = pd.read_csv(run / "manifest.csv")
    sigma, arch, n_rnn = cfg["sigma"], cfg["arch"], cfg["n_rnn"]
    items = [(r.step, r.epoch, run / r.file) for r in man.itertuples()][:: a.every]
    if items[-1][0] != man.step.iloc[-1]:
        items.append((man.step.iloc[-1], man.epoch.iloc[-1], run / man.file.iloc[-1]))
    out = Path(a.out) if a.out else run / "sanity_metrics.csv"
    convert = lambda sd: sd
else:
    run = Path(a.legacy)
    sigma, arch, n_rnn = a.sigma, a.arch, 128
    items = [(None, 0.0, run / "checkpoint_init.pt")]
    for p in sorted(run.glob("checkpoint_ep*.pt")):
        items.append((None, float(p.stem[-3:]), p))
    out = Path(a.out) if a.out else Path("results/sanity") / ("legacy_" + "_".join(run.parts[-4:]) + ".csv")
    convert = legacy_to_new

es = EvalSet(load_split(sigma, "val"), dev)
model = TwoHeadRNN(arch, 2, n_rnn).to(dev)
rows = []
for step, epoch, path in items:
    model.load_state_dict(convert(torch.load(path, map_location=dev)))
    m = evaluate(model, es)
    h = hidden_at_evidence(model, es)
    rows.append({"step": step, "epoch": epoch, **{k: m[k] for k in (
        "acc_report", "acc_predict", "acc_report_conflict", "acc_report_ambiguous",
        "agree_lastev", "agree_bayes_report", "bayes_override_rate")},
        "pr_all_evidence": participation_ratio(h), "pr_final_evidence": participation_ratio(h[:, -1])})
df = pd.DataFrame(rows)
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
whole = df[np.isclose(df.epoch, df.epoch.round())]
pd.set_option("display.width", 200)
print(whole.round(3).to_string(index=False))
print("wrote", out)
