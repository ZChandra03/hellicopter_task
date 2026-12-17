#!/usr/bin/env python3
"""Figure 5: hazard gating, behaviourally and causally.

A-C  retention of the previous belief by Bayes-hazard quartile, stage 1
     (dashed) vs final (solid), per architecture (sigma = 1, joint, 10 seeds),
     with the Bayesian observer and a fixed-leak integrator.
D    state patching: retention when the pre-item state is taken from a
     low- vs high-hazard donor with matched belief, for each sigma and
     architecture (final networks), with the Bayesian reference.
E    imposing a decoded hazard h* (GRU/LSTM, sigma = 1) vs an observer told h*.

    python scripts/fig5_gating.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _path  # noqa: F401,E402
from helitask.data import load_split  # noqa: E402
from helitask.observers import bayes_observer  # noqa: E402
from helitask.statespace import _retention_by_bin  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
R = PAPER / "results"
OUT = R / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
import _style  # noqa: E402
_style.apply(14)
cols = {"gru": "#2a7de1", "lstm": "#f07030", "rnn": "#10b090"}
C_B, C_LEAK = "#c0392b", "#8a8a8a"
fig = plt.figure(figsize=(14, 6.6))
gs = fig.add_gridspec(2, 6, hspace=0.45, wspace=0.9)

# references
v = load_split(1.0, "val")
b = bayes_observer(v.evidence, 1.0)
Lp, hz, llr = np.clip(b["log_odds"][:, -2], -8, 8), b["hazard_mean"][:, -2], b["llr"][:, -1]


def prof(z):
    o = _retention_by_bin(z, Lp, llr, hz, 4, "x")
    return [o[f"x_retain_rel_q{j}"] for j in range(1, 5)]


zl = np.zeros(len(llr))
for k in range(20):
    zl = 0.4 * zl + b["llr"][:, k]
ref_b, ref_l = prof(b["log_odds"][:, -1]), prof(zl)
T = pd.read_csv(R / "statespace" / "sigma_1" / "stage_table.csv")
q = np.arange(1, 5)
for c, arch in enumerate(["gru", "lstm", "rnn"]):
    ax = fig.add_subplot(gs[0, 2 * c:2 * c + 2])
    g = T[(T.arch == arch) & (T.objective == "joint")]
    for st, ls, lab in (("heuristic", "--", "stage 1"), ("bayesian", "-", "final")):
        gg = g[g.stage == st]
        Y = gg[[f"net_retain_rel_q{j}" for j in q]].values
        for y in Y:
            ax.plot(q, y, ls, color=cols[arch], lw=0.5, alpha=0.3)
        ax.plot(q, np.median(Y, 0), ls, color=cols[arch], lw=2.2, marker="o", ms=4, label=f"{arch.upper()} {lab}")
    ax.plot(q, ref_b, "-", color=C_B, lw=1.5, marker="s", ms=4, label="Bayes")
    ax.plot(q, ref_l, "-", color=C_LEAK, lw=1.2, marker="^", ms=4, label="fixed leak 0.4")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(q)
    ax.set_xticklabels(["q1\nlow", "q2", "q3", "q4\nhigh"])
    ax.set_ylim(-0.45, 0.5)
    ax.set_title(f"{'ABC'[c]}  {arch.upper()}", loc="left", fontsize=_style.fs(9.5))
    if c == 0:
        ax.set_ylabel("retention of previous belief")
    ax.legend(fontsize=_style.fs(5.5), frameon=False, loc="lower left")

# D: patching across sigma
ax = fig.add_subplot(gs[1, 0:4])
xt, xl = [], []
x0 = 0
for s in (1, 2, 3):
    P = pd.read_csv(R / "causal" / f"sigma_{s}" / "patch_final_joint.csv")
    for arch in ["bayes", "gru", "lstm", "rnn"]:
        g = P[P.arch == arch]
        for j, (cond, hatch) in enumerate((("low_hazard_donor", None), ("high_hazard_donor", "//"))):
            vals = g[g.condition == cond].retain.values
            col = C_B if arch == "bayes" else cols[arch]
            ax.bar(x0 + j * 0.38, np.median(vals), width=0.36, color=col, alpha=0.9 if j == 0 else 0.55,
                   hatch=hatch, edgecolor="white", lw=0)
            if arch != "bayes":
                ax.scatter(np.full(len(vals), x0 + j * 0.38), vals, s=5, color="k", alpha=0.5, zorder=3)
        xt.append(x0 + 0.19)
        xl.append(("Bayes" if arch == "bayes" else arch.upper()) + (f"\nσ = {s}" if arch == "gru" else ""))
        x0 += 1
    x0 += 0.6
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks(xt)
ax.set_xticklabels(xl, fontsize=_style.fs(7.5))
ax.set_ylabel("retention after patching")
ax.set_title("D  state patching (solid: low-, hatched: high-hazard donor)",
             loc="left", fontsize=_style.fs(9.5))

# E: impose hazard
ax = fig.add_subplot(gs[1, 4:6])
C = pd.read_csv(R / "causal" / "sigma_1" / "causal_final_joint.csv")
F = pd.read_csv(R / "causal" / "sigma_1" / "fixed_hazard_observer_retention.csv", index_col=0).iloc[:, 0]
ax.plot(F.index, F.values, "-", color=C_B, lw=1.8, label="observer told h = h*")
for arch in ["gru", "lstm"]:
    g = C[(C.arch == arch) & C.condition.str.startswith("set_h=")].copy()
    g["h"] = g.condition.str.slice(6).astype(float)
    qq = g.groupby("h").retain_all.quantile([.25, .5, .75]).unstack()
    ax.plot(qq.index, qq[0.5], "o", color=cols[arch], ms=6, label=arch.upper())
    ax.vlines(qq.index, qq[0.25], qq[0.75], color=cols[arch])
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("decoded hazard imposed at every step (h*)")
ax.set_ylabel("retention (all trials)")
ax.set_title("E  imposing hazard", loc="left", fontsize=_style.fs(9.5))
ax.legend(fontsize=_style.fs(7.5), frameon=False)
fig.savefig(OUT / "fig5_gating.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT / "fig5_gating.pdf", bbox_inches="tight")
print("wrote", OUT / "fig5_gating.png")
