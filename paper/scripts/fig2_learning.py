#!/usr/bin/env python3
"""Figure 2: learning goes through a hazard-blind stage, then a hazard-gated one
(sigma = 1 by default, joint objective, 10 seeds; thin lines = seeds).

Rows: (1) hazard-head accuracy and hazard decodability from the full state;
(2) retention of the previous belief in the lowest (q1) and highest (q4)
Bayes-hazard quartile, with Bayes references; (3) report accuracy on trials
where the last evidence is misleading, and the prior weight b/a.

    python scripts/fig2_learning.py --sigma 1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _path  # noqa: F401,E402
from helitask.data import sigma_key  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--objective", default="joint")
a = ap.parse_args()
sk = sigma_key(a.sigma)
OUT = PAPER / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C1, C2 = "#2a7de1", "#c0392b"
archs = ["gru", "lstm", "rnn"]
fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True)


def trace(ax, df, col, color, label, smooth=1):
    piv = df.pivot_table(index="epoch", columns="seed", values=col)
    if smooth > 1:
        piv = piv.rolling(smooth, center=True, min_periods=1).median()
    for s in piv.columns:
        ax.plot(piv.index, piv[s], color=color, lw=0.5, alpha=0.35)
    ax.plot(piv.index, piv.median(axis=1), color=color, lw=2, label=label)


bayes_ref = None
for c, arch in enumerate(archs):
    F, S = [], []
    for seed in range(10):
        d = PAPER / "results" / "runs" / sk / arch / a.objective / f"seed_{seed}"
        f = pd.read_csv(d / "features.csv")
        f["seed"] = seed
        F.append(f)
        s = pd.read_csv(d / "statespace.csv")
        s["seed"] = seed
        S.append(s)
    F, S = pd.concat(F), pd.concat(S)
    F = F[F.epoch > 0]
    bayes_ref = (S.bayes_retain_rel_q1.median(), S.bayes_retain_rel_q4.median())
    ax = axes[0, c]
    trace(ax, F, "acc_predict", C1, "hazard-head accuracy", smooth=3)
    trace(ax, F, "dec_hmean", "#e08a00", "hazard R² (full state)", smooth=3)
    ax.set_ylim(-0.05, 1)
    ax.set_title(arch.upper(), fontsize=11)
    ax = axes[1, c]
    trace(ax, S, "net_retain_rel_q1", C1, "retention, low hazard (q1)")
    trace(ax, S, "net_retain_rel_q4", C2, "retention, high hazard (q4)")
    ax.axhline(bayes_ref[0], color=C1, ls=":", lw=1)
    ax.axhline(bayes_ref[1], color=C2, ls=":", lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylim(-0.5, 0.5)
    ax = axes[2, c]
    trace(ax, F, "acc_report_conflict", "#555555", "accuracy, misleading-last-evidence trials", smooth=3)
    trace(ax, F, "prior_weight", "#8e44ad", "prior weight b/a", smooth=3)
    ax.set_xlabel("training epoch")
    ax.set_xlim(0, 30)
for r, t in enumerate(("hazard behaviour and representation", "hazard gating (dotted: Bayes)",
                       "Bayes-like report")):
    axes[r, 0].set_ylabel(t)
    axes[r, 0].legend(fontsize=7, frameon=False, loc="upper left")
fig.suptitle(f"{sk}, {a.objective} objective: medians (thick) and individual seeds (thin)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / f"fig2_learning_{sk}.png", dpi=200)
fig.savefig(OUT / f"fig2_learning_{sk}.pdf")
print("wrote", OUT / f"fig2_learning_{sk}.png")
