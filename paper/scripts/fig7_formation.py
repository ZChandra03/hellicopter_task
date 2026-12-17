#!/usr/bin/env python3
"""Figure 7: how the gated structure forms (incubation -> promotion -> gating).

Joint objective, curves aligned to each run's hazard-accuracy t50 (x = 0),
median and IQR over 10 seeds per architecture. Slow-mode panel from
results/dynamics (5 seeds).

    python scripts/fig7_formation.py --sigma 1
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
a = ap.parse_args()
sk = sigma_key(a.sigma)
OUT = PAPER / "results" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
cols = {"gru": "#2a7de1", "lstm": "#f07030", "rnn": "#10b090"}
A = pd.read_csv(PAPER / "results" / "statespace" / sk / "aligned_joint.csv")
A["bin"] = (A.rel_epoch * 2).round() / 2
A = A[(A.bin >= -6) & (A.bin <= 12)]
dyn_path = PAPER / "results" / "dynamics" / sk / "dynamics_all.csv"
Dy = pd.read_csv(dyn_path) if dyn_path.exists() else None
panels = [
    ("dec_hmean_full", "A  incubation: hazard R², full state", (0, 1)),
    ("dec_hmean_k2", "B  promotion: hazard R², top-2 PCs", (0, 1)),
    ("var_outside_ref2", "C  variance outside the stage-1 plane", (0, 1)),
    ("angles_fin3_mean", "D  angle of top-3 subspace to final (°)", (0, 80)),
    ("cycle_lam1", "E  slowest |λ| of one evidence cycle", (0, 1.1)),
    ("net_retain_rel_q4", "F  gating: retention at high hazard (q4)", (-0.45, 0.1)),
]
fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
for ax, (m, title, yl) in zip(axes.flat, panels):
    src = A
    if m == "cycle_lam1":
        if Dy is None:
            continue
        src = Dy[Dy.objective == "joint"].copy()
        src["bin"] = src.rel_epoch.round()
        src = src[(src.bin >= -6) & (src.bin <= 12)]
    for arch in ["gru", "lstm", "rnn"]:
        g = src[src.arch == arch]
        q = g.groupby("bin")[m].quantile([.25, .5, .75]).unstack()
        ax.plot(q.index, q[0.5], color=cols[arch], lw=2, label=arch.upper())
        ax.fill_between(q.index, q[0.25], q[0.75], color=cols[arch], alpha=.15, lw=0)
    if m == "net_retain_rel_q4":
        ax.axhline(A.bayes_retain_rel_q4.median(), color="#c0392b", ls=":", lw=1.2, label="Bayes")
        ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="gray", ls="--", lw=0.8)
    ax.set_ylim(*yl)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.grid(alpha=0.15)
for ax in axes[1]:
    ax.set_xlabel("epochs from hazard-accuracy t50")
axes[0, 0].legend(fontsize=8, frameon=False)
axes[1, 2].legend(fontsize=8, frameon=False, loc="lower left")
fig.suptitle(f"{sk}, joint objective: formation of the hazard-gated solution (median, IQR across seeds)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / f"fig7_formation_{sk}.png", dpi=200)
fig.savefig(OUT / f"fig7_formation_{sk}.pdf")
print("wrote", OUT / f"fig7_formation_{sk}.png")
