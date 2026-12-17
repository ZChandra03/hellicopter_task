#!/usr/bin/env python3
"""Figure 8: what gating needs (sigma = 1, final networks, 10 seeds).

For each objective x architecture: hazard representation (full-state R^2),
hazard in the leading plane (top-2 PC R^2), dimension (participation ratio),
and hazard gating (high-hazard retention q4; Bayes = -0.34).

    python scripts/fig8_controls.py --sigma 1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=int, default=1)
a = ap.parse_args()
T = pd.read_csv(PAPER / "results" / "statespace" / f"sigma_{a.sigma}" / "stage_table.csv")
T = T[T.stage == "bayesian"]
OUT = PAPER / "results" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
import _style  # noqa: E402
_style.apply(15)
cols = {"gru": "#2a7de1", "lstm": "#f07030", "rnn": "#10b090"}
objs = [("joint", "joint"), ("report", "report\nonly"),
        ("lastev_joint", "last-ev.\nreport\n+ hazard"), ("hazard", "hazard\nonly")]
panels = [("dec_hmean_full", "A  hazard R², full state", (0, 1)),
          ("dec_hmean_k2", "B  hazard R², top-2 PCs", (0, 1)),
          ("pr_full", "C  participation ratio", None),
          ("net_retain_rel_q4", "D  retention, high hazard", (-0.45, 0.15))]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, (m, title, yl) in zip(axes, panels):
    for j, (o, lab) in enumerate(objs):
        for k, arch in enumerate(["gru", "lstm", "rnn"]):
            v = T[(T.objective == o) & (T.arch == arch)][m].values
            if m == "net_retain_rel_q4" and o == "hazard":
                continue  # report head untrained
            x = j + (k - 1) * 0.26
            ax.bar(x, np.median(v), width=0.24, color=cols[arch], label=arch.upper() if j == 0 else None)
            ax.scatter(np.full(len(v), x), v, s=4, color="k", alpha=0.5, zorder=3)
    if m == "net_retain_rel_q4":
        ax.axhline(-0.34, color="#c0392b", ls=":", lw=1.2)
        ax.text(3.45, -0.33, "Bayes", color="#c0392b", fontsize=_style.fs(7), ha="right")
        ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(objs)))
    ax.set_xticklabels([l for _, l in objs], fontsize=_style.fs(7))
    if yl:
        ax.set_ylim(*yl)
    ax.set_title(title, loc="left", fontsize=_style.fs(9.5))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=_style.fs(8), frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
fig.tight_layout()
fig.savefig(OUT / f"fig8_controls_sigma_{a.sigma}.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT / f"fig8_controls_sigma_{a.sigma}.pdf", bbox_inches="tight")
print("wrote", OUT / f"fig8_controls_sigma_{a.sigma}.png")
