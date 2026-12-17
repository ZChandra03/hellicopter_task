#!/usr/bin/env python3
"""Summarise latent-circuit fits (results/circuits/sigma_k/latent_circuits.csv):
median [IQR] over seeds per arch x stage x k, and a figure of report/hazard
agreement vs circuit size.

    python scripts/analyze_circuits.py --sigma 1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import _path  # noqa: F401,E402
from helitask.data import sigma_key  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
a = ap.parse_args()
out = PAPER / "results" / "circuits" / sigma_key(a.sigma)
d = pd.read_csv(out / "latent_circuits.csv").drop_duplicates(["arch", "objective", "seed", "stage", "k"], keep="last")
M = ["lc_pc_r2", "lc_rep_agree", "lc_haz_agree", "proj_rep_agree", "proj_haz_agree"]
g = d.groupby(["objective", "arch", "stage", "k"])
s = g[M].median().add_suffix("_med").join(g[M].quantile(.25).add_suffix("_q1")).join(
    g[M].quantile(.75).add_suffix("_q3")).join(g.seed.nunique().rename("n"))
s.to_csv(out / "circuit_summary.csv")
stages = ["heuristic", "transition", "final"]
cols = {"heuristic": "#888888", "transition": "#e0a020", "final": "#2a7de1"}
for obj, dd in d.groupby("objective"):
    archs = sorted(dd.arch.unique())
    fig, axes = plt.subplots(len(archs), 3, figsize=(12, 3.2 * len(archs)), squeeze=False)
    for r, arch in enumerate(archs):
        for c, (m, t) in enumerate((("lc_rep_agree", "report agreement"), ("lc_haz_agree", "hazard agreement"),
                                    ("lc_pc_r2", "R² of teacher PC trajectories"))):
            ax = axes[r, c]
            for st in stages:
                q = dd[(dd.arch == arch) & (dd.stage == st)].groupby("k")[m].quantile([.25, .5, .75]).unstack()
                if len(q):
                    ax.plot(q.index, q[0.5], "o-", color=cols[st], label=st, lw=2)
                    ax.fill_between(q.index, q[0.25], q[0.75], color=cols[st], alpha=.15, lw=0)
            ax.set_title(f"{arch.upper()}: {t}", fontsize=9)
            ax.set_xlabel("latent circuit size k")
            ax.grid(alpha=.2)
        axes[r, 0].legend(fontsize=8)
    fig.suptitle(f"{sigma_key(a.sigma)}, {obj}: k-unit GRU circuits fitted to the network's top-k PC dynamics", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"circuit_size_{obj}.png", dpi=130)
pd.set_option("display.width", 250)
print(s[[f"{m}_med" for m in M] + ["n"]].round(3).to_string())
