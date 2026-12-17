#!/usr/bin/env python3
"""Hazard-blind pre-training as a structural prior (direction 7 of LIT_NOTES.md).

Runs: joint objective at σ = 1 after P epochs of report-only pre-training on a
hazard-blind task (train.py `pre_task`):

* ``lastev``: report the sign of the last sample, on all trials;
* ``lowh``: report the true final state, on trials with hazard < 0.2 only (a
  stable world, where integrating everything is close to optimal).

Baseline: the ordinary joint runs (P = 0), same seeds and initial weights.

For each run and checkpoints every 0.5 epoch up to 15, then every epoch, after
the switch to the joint objective: retention q1..q4 (statespace.gating), full-state
hazard R² (cross-validated ridge on the Bayes hazard mean, items 6–19), report
and hazard accuracy. Events as in analyze_stage_order.py, in epochs after the switch:
t_integrate (q1 > 0.1), t_hazard (R² > 0.5), t_gate (q4 < −0.2 and q1 > 0.05,
two checkpoints).

    python scripts/analyze_pretrain.py --seeds 0 1 2 3 4
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import _path  # noqa: F401,E402
import _style  # noqa: E402
from helitask import statespace as ss  # noqa: E402
from helitask.data import load_split, sigma_key  # noqa: E402
from helitask.evaluation import EvalSet, evaluate  # noqa: E402
from helitask.features import cv_ridge_r2  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)
dev = torch.device("cuda")
es = EvalSet(load_split(a.sigma, "val"), dev)
B = es.bayes
idx = es.ev_idx
K = len(idx)
N = len(es.x)
folds = np.repeat((np.arange(N) % 5)[:, None], K - 6, axis=1).reshape(-1)
HZ = B["hazard_mean"][:, 5:K - 1].reshape(-1)
R = Path(__file__).resolve().parents[1] / "results"
runs = R / "runs" / sigma_key(a.sigma)
out = R / "pretrain" / sigma_key(a.sigma)
out.mkdir(parents=True, exist_ok=True)


def conditions(arch):
    c = ["joint"]
    for d in sorted((runs / arch).glob("joint_pre-*")):
        c.append(d.name)
    return c


for arch in a.arch:
    for cond in conditions(arch):
        for seed in a.seeds:
            d = runs / arch / cond / f"seed_{seed}"
            f = out / f"{arch}_{cond}_seed{seed}.csv"
            if not (d / "done.json").exists() or (f.exists() and not a.force):
                continue
            cfg = json.loads((d / "config.json").read_text())
            man = pd.read_csv(d / "manifest.csv")
            want = list(np.arange(0, 15.01, 0.5)) + list(range(16, int(man.epoch.max()) + 1))
            steps = sorted({int(man.step.iloc[(man.epoch - w).abs().idxmin()]) for w in want})
            model = TwoHeadRNN(arch, cfg["n_input"], cfg["n_rnn"]).to(dev)
            rows = []
            for st in steps:
                model.load_state_dict(torch.load(d / f"ckpt/step_{st:06d}.pt", map_location=dev))
                S = ss.full_states(model, es)
                X = S[:, idx[5:K - 1]].reshape(-1, S.shape[-1]).astype(np.float64)
                g = ss.gating(model, es)
                ev = evaluate(model, es)
                rows.append({"arch": arch, "cond": cond, "seed": seed, "epoch": st / cfg["steps_per_epoch"],
                             "hazard_r2": cv_ridge_r2(X, HZ, folds), "acc_report": ev["acc_report"],
                             "acc_predict": ev["acc_predict"], "acc_conflict": ev["acc_report_conflict"],
                             **{f"q{j}": g[f"net_retain_rel_q{j}"] for j in range(1, 5)}})
            pd.DataFrame(rows).to_csv(f, index=False)
            print(arch, cond, seed, flush=True)

df = pd.concat([pd.read_csv(f) for f in sorted(out.glob("*_seed*.csv"))], ignore_index=True)
df = df[df.seed.isin(a.seeds)]


def first(ep, cond, persist=2):
    cond = np.asarray(cond, bool)
    for i in range(len(cond) - persist + 1):
        if cond[i:i + persist].all():
            return float(ep[i])
    return np.nan


ev = []
for (arch, cond, seed), g in df.groupby(["arch", "cond", "seed"]):
    g = g.sort_values("epoch")
    e = g.epoch.values
    m = re.match(r"joint_pre-(\w+?)(\d+(?:\.\d+)?)$", cond)
    late = g[g.epoch >= g.epoch.max() - 5]
    ev.append({"arch": arch, "cond": cond, "seed": seed,
               "pre_task": m.group(1) if m else "none", "pre_epochs": float(m.group(2)) if m else 0.0,
               "start_q1": g.q1.iloc[0], "start_q4": g.q4.iloc[0], "start_hazard_r2": g.hazard_r2.iloc[0],
               "start_acc": g.acc_report.iloc[0],
               "t_integrate": first(e, g.q1.values > 0.1), "t_hazard": first(e, g.hazard_r2.values > 0.5, 1),
               "t_gate": first(e, (g.q4.values < -0.2) & (g.q1.values > 0.05)),
               **{f"final_{c}": float(late[c].mean()) for c in ["q1", "q4", "hazard_r2", "acc_report", "acc_conflict"]}})
ev = pd.DataFrame(ev)
ev.to_csv(out / "events.csv", index=False)


def med(x):
    x = np.asarray(x, float)
    n = int(np.sum(~np.isnan(x)))
    x = x[~np.isnan(x)]
    return "n/a" if not n else f"{np.median(x):.2f} [{np.percentile(x, 25):.2f}, {np.percentile(x, 75):.2f}] (n={n})"


L = [f"# Hazard-blind pre-training, {sigma_key(a.sigma)} (auto-generated by analyze_pretrain.py)\n",
     "Times are epochs after the switch to the joint objective; never-reached events count as missing "
     "(the number of runs that reach them is given). Paired differences against the baseline (same seed, "
     "same initial weights), with Wilcoxon p.\n"]
for arch in a.arch:
    L.append(f"\n## {arch}\n")
    L.append("| condition | start q1/q4 | start hazard R² | t_integrate | t_hazard | t_gate | gated | final q1 | final q4 | "
             "Δt_gate vs baseline |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    base = ev[(ev.arch == arch) & (ev.cond == "joint")].set_index("seed")
    for cond, e in ev[ev.arch == arch].groupby("cond", sort=False):
        e = e.set_index("seed")
        diff = (e.t_gate - base.t_gate.reindex(e.index)).dropna()
        dtxt = "—" if cond == "joint" or len(diff) < 2 else \
            f"{diff.median():+.2f} (n={len(diff)}, p={wilcoxon(diff).pvalue if np.any(diff != 0) else 1:.3f})"
        L.append(f"| {cond} | {e.start_q1.median():+.2f}/{e.start_q4.median():+.2f} | {e.start_hazard_r2.median():.2f} | "
                 f"{med(e.t_integrate)} | {med(e.t_hazard)} | {med(e.t_gate)} | {int(e.t_gate.notna().sum())}/{len(e)} | "
                 f"{med(e.final_q1)} | {med(e.final_q4)} | {dtxt} |")
(out / "RESULTS_auto.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))

# ------------------------------------------------------------------ figure
_style.apply(13)
conds = ["joint", "joint_pre-lastev5", "joint_pre-lastev15", "joint_pre-lowh5", "joint_pre-lowh15"]
labels = ["no pre-training", "last-evidence, 5 ep", "last-evidence, 15 ep", "stable world, 5 ep", "stable world, 15 ep"]
cols = ["#000000", "#9ecae1", "#08519c", "#fdae6b", "#a63603"]
fig, axes = plt.subplots(3, len(a.arch), figsize=(13, 9), sharex=True, squeeze=False)
for j, arch in enumerate(a.arch):
    for cond, lab, col in zip(conds, labels, cols):
        sub = df[(df.arch == arch) & (df.cond == cond)]
        if not len(sub):
            continue
        grid = np.arange(0, 30.01, 0.5)
        for i, c in enumerate(["hazard_r2", "q1", "q4"]):
            Y = np.array([np.interp(grid, g.sort_values("epoch").epoch, g.sort_values("epoch")[c])
                          for _, g in sub.groupby("seed")])
            axes[i, j].plot(grid, np.median(Y, 0), color=col, label=lab)
    axes[0, j].set_title(arch.upper(), fontsize=_style.fs(10))
    for i in (1, 2):
        axes[i, j].axhline(0, color="k", lw=0.5)
    axes[1, j].axhline(0.38, color="k", ls="--", lw=0.8)
    axes[2, j].axhline(-0.34, color="k", ls="--", lw=0.8)
axes[0, 0].set_ylabel("hazard R² (full state)")
axes[1, 0].set_ylabel("retention, low hazard (q1)")
axes[2, 0].set_ylabel("retention, high hazard (q4)")
axes[0, -1].legend(fontsize=_style.fs(7.5), frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.supxlabel("epochs after switching to the joint objective (medians over 5 seeds; dashed: Bayes)",
              fontsize=_style.fs(9))
fig.tight_layout()
fig.savefig(out / "pretrain_curves.png", dpi=150, bbox_inches="tight")
for ext in ("png", "pdf"):
    fig.savefig(R / "figures" / f"fig11_pretrain_{sigma_key(a.sigma)}.{ext}", dpi=200, bbox_inches="tight")
