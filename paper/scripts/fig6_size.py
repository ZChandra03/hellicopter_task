#!/usr/bin/env python3
"""Figure 6: functional size and dynamics of each stage (sigma = 1, joint).

A  confined rollouts: report agreement with the unconstrained network when the
   state is projected onto its top-k PCs at every step (10 seeds).
B  the same for the hazard head.
C  latent-circuit fits: report agreement of a k-unit latent circuit (5 seeds).
D  slow modes: largest |eigenvalue| of the zero-evidence cycle map, stage 1 vs
   final, per objective (5 seeds); the final joint network gains one mode at 1.

    python scripts/fig6_size.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
R = PAPER / "results"
OUT = R / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
cols = {"gru": "#2a7de1", "lstm": "#f07030", "rnn": "#10b090"}
archs = ["gru", "lstm", "rnn"]
T = pd.read_csv(R / "statespace" / "sigma_1" / "stage_table.csv")
T = T[T.objective == "joint"]
L = pd.read_csv(R / "circuits" / "sigma_1" / "latent_circuits.csv")
L = L[L.objective == "joint"]
Dy = pd.read_csv(R / "dynamics" / "sigma_1" / "stage_table.csv")
ks = [1, 2, 3, 4, 5, 6, 8]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, (pref, title) in zip(axes[:2], (("fd_rep_agree_k", "A  confined to top-k PCs: report"),
                                        ("fd_haz_agree_k", "B  confined to top-k PCs: hazard head"))):
    for arch in archs:
        for st, ls in (("heuristic", "--"), ("bayesian", "-")):
            g = T[(T.arch == arch) & (T.stage == st)]
            Y = g[[f"{pref}{k}" for k in ks]].values
            if pref.startswith("fd_haz") and st == "heuristic":
                continue  # hazard head is at chance in stage 1
            ax.plot(ks, np.nanmedian(Y, 0), ls, color=cols[arch], lw=2, marker="o", ms=3,
                    label=f"{arch.upper()} {'stage 1' if st == 'heuristic' else 'final'}")
    ax.set_xticks(ks)
    ax.set_xlabel("k (PCs kept)")
    ax.set_ylabel("agreement with full network")
    ax.set_ylim(0.45, 1.01)
    ax.axhline(0.95, color="gray", lw=0.6, ls=":")
    ax.set_title(title, loc="left", fontsize=9.5)
axes[0].legend(fontsize=6.5, frameon=False, loc="lower right")
ax = axes[2]
for arch in archs:
    for st, ls in (("heuristic", "--"), ("final", "-")):
        g = L[(L.arch == arch) & (L.stage == st)]
        if g.empty:
            continue
        q = g.groupby("k").lc_rep_agree.median()
        ax.plot(q.index, q.values, ls, color=cols[arch], lw=2, marker="o", ms=3)
ax.set_xlabel("latent circuit size (units)")
ax.set_ylabel("report agreement")
ax.set_ylim(0.45, 1.01)
ax.axhline(0.95, color="gray", lw=0.6, ls=":")
ax.set_title("C  latent-circuit fit (dashed: stage 1)", loc="left", fontsize=9.5)
ax = axes[3]
objs = [("joint", "joint"), ("report", "report"), ("lastev_joint", "last-ev.\n+ hazard")]
for j, (o, lab) in enumerate(objs):
    for k, arch in enumerate(archs):
        for i, st in enumerate(("heuristic", "bayesian")):
            v = Dy[(Dy.objective == o) & (Dy.arch == arch) & (Dy.stage == st)].cycle_lam1.values
            x = j + (k - 1) * 0.28 + (i - 0.5) * 0.12
            ax.scatter(np.full(len(v), x), v, s=10, color=cols[arch], alpha=0.35 if i == 0 else 1,
                       marker="o" if i else "x", label=(f"{arch.upper()}" if (j == 0 and i == 1) else None))
ax.axhline(1, color="k", lw=0.5)
ax.set_xticks(range(len(objs)))
ax.set_xticklabels([l for _, l in objs], fontsize=8)
ax.set_ylabel("slowest |λ|, one evidence cycle")
ax.set_ylim(0.3, 1.08)
ax.set_title("D  slow modes (x: stage 1, o: final)", loc="left", fontsize=9.5)
ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.suptitle("σ = 1, joint objective: stage 1 is one-dimensional with no persistent mode; "
             "the final solution needs 3–8 dimensions and gains one |λ| ≈ 1 mode", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig6_size.png", dpi=200)
fig.savefig(OUT / "fig6_size.pdf")
print("wrote", OUT / "fig6_size.png")
