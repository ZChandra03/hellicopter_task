#!/usr/bin/env python3
"""Figure 3: stage order per run, across noise levels (joint objective).

For each sigma x architecture, each seed is a row with three event times:
  t_integrate  low-hazard retention (q1) > 0.1   (any belief carried over)
  t_hazard     hazard R^2 from the full state > 0.5
  t_invert     high-hazard retention (q4) < -0.2  (hazard-gated inversion)
from results/stage_order/stage_order.csv (scripts/analyze_stage_order.py).
Runs that never reach an event are marked at the right edge.

    python scripts/fig3_stage_order.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
D = pd.read_csv(PAPER / "results" / "stage_order" / "stage_order.csv")
D = D[D.objective == "joint"]
OUT = PAPER / "results" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
ev = [("t_integrate", "#2a7de1", "o", "carry-over begins (q1 > 0.1)"),
      ("t_hazard", "#e08a00", "D", "hazard decodable (R² > 0.5)"),
      ("t_invert", "#c0392b", "s", "gated inversion (q4 < −0.2)")]
sigmas = sorted(D.sigma.unique())
archs = ["gru", "lstm", "rnn"]
fig, axes = plt.subplots(len(sigmas), 3, figsize=(12, 2.6 * len(sigmas)), sharex=True, squeeze=False)
XMAX = 31
for r, s in enumerate(sigmas):
    for c, arch in enumerate(archs):
        ax = axes[r, c]
        g = D[(D.sigma == s) & (D.arch == arch)].sort_values("t_invert", na_position="last").reset_index(drop=True)
        for i, row in g.iterrows():
            xs = [row[e] if np.isfinite(row[e]) else np.nan for e, *_ in ev]
            fin = [x for x in xs if np.isfinite(x)]
            if fin:
                ax.plot([min(fin), max(fin)], [i, i], color="#bbbbbb", lw=1, zorder=1)
            for (e, col, mk, lab), x in zip(ev, xs):
                if np.isfinite(x):
                    ax.scatter(x, i, color=col, marker=mk, s=22, zorder=3, label=lab if i == 0 else None)
                else:
                    ax.scatter(XMAX, i, facecolor="none", edgecolor=col, marker=mk, s=22, zorder=3)
        ax.set_yticks([])
        ax.set_xlim(0, XMAX + 1)
        if r == 0:
            ax.set_title(arch.upper(), fontsize=11)
        if c == 0:
            ax.set_ylabel(f"σ = {s}\n(seeds)")
        if r == len(sigmas) - 1:
            ax.set_xlabel("training epoch (open marker: never reached)")
axes[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
fig.suptitle("Stage order per run (joint objective): hazard-blind carry-over, hazard representation, gated inversion",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig3_stage_order.png", dpi=200)
fig.savefig(OUT / "fig3_stage_order.pdf")
print("wrote", OUT / "fig3_stage_order.png")
