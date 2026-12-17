#!/usr/bin/env python3
"""Figure 1: task, reference strategies, and the hazard-gating diagnostic.

A  one example trial (sigma = 1): evidence, latent state, Bayes belief and
   Bayes hazard estimate after each item.
B  report accuracy of the Bayesian observer, the last-evidence rule and the
   best fixed-leak integrator at each noise level (validation set).
C  retention of the previous belief by hazard quartile (sigma = 1): Bayes
   inverts at high hazard; hazard-blind integrators never do.

    python scripts/fig1_task.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _path  # noqa: F401,E402
from helitask.data import load_split  # noqa: E402
from helitask.observers import bayes_observer  # noqa: E402
from helitask.statespace import _retention_by_bin  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
C_BAYES, C_LAST, C_LEAK, C_LEAK2 = "#c0392b", "#555555", "#2a7de1", "#8fb8ee"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
import _style  # noqa: E402
_style.apply(13)


def leaky(llr, lam):
    z = np.zeros(len(llr))
    for k in range(llr.shape[1]):
        z = lam * z + llr[:, k]
    return z


fig = plt.figure(figsize=(13, 3.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1.1], wspace=0.75)

# A: example trial
v = load_split(1.0, "val")
b = bayes_observer(v.evidence, 1.0)
sw = (np.diff(v.states, axis=1) != 0).sum(1)
cand = np.where((sw >= 2) & (sw <= 4) & (v.true_hazard > 0.15) & (v.true_hazard < 0.35))[0]
i = cand[0]
k = np.arange(1, 21)
ax = fig.add_subplot(gs[0])
ax.step(k, v.states[i], where="mid", color="k", lw=1.2, label="latent state")
ax.scatter(k, v.evidence[i], s=14, color=C_LAST, zorder=3, label="evidence $e_k$")
ax.plot(k, np.tanh(b["log_odds"][i] / 2) * 1.0, color=C_BAYES, lw=1.8, label="Bayes belief (2P(+)−1)")
ax.set_xlabel("evidence item k")
ax.set_ylim(-3.2, 3.2)
ax.set_xticks([1, 5, 10, 15, 20])
ax2 = ax.twinx()
ax2.plot(k, b["hazard_mean"][i], color="#e08a00", lw=1.5, ls="--")
ax2.set_ylim(0, 1)
ax2.set_ylabel("Bayes E[h]", color="#e08a00")
ax2.spines["top"].set_visible(False)
ax.set_title(f"A  example trial (σ = 1, h = {v.true_hazard[i]:.2f})", loc="left", fontsize=_style.fs(10))
ax.legend(fontsize=_style.fs(6.5), loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, ncol=3)

# B: accuracy by sigma
ax = fig.add_subplot(gs[1])
rows = []
for s in (1, 2, 3):
    vs = load_split(float(s), "val")
    bs = bayes_observer(vs.evidence, float(s))
    y = vs.true_report
    accs = {lam: np.mean(np.sign(leaky(bs["llr"], lam)) == y) for lam in np.round(np.arange(0, 1.0, 0.05), 2)}
    lam_best = max(accs, key=accs.get)
    rows.append((s, np.mean(bs["report"] == y), np.mean(np.sign(vs.evidence[:, -1]) == y), accs[lam_best], lam_best))
x = np.arange(3)
w = 0.26
for j, (lab, col) in enumerate((("Bayesian observer", C_BAYES), ("last evidence", C_LAST), ("best fixed leak", C_LEAK))):
    vals = [r[1 + j] for r in rows]
    ax.bar(x + (j - 1) * w, vals, width=w - 0.02, color=col, label=lab)
for xi, r in zip(x, rows):
    ax.text(xi + w, r[3] + 0.008, f"λ={r[4]:.2f}", ha="center", fontsize=_style.fs(7), color=C_LEAK)
ax.set_xticks(x)
ax.set_xticklabels([f"σ = {s}" for s in (1, 2, 3)])
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("report accuracy")
ax.set_title("B  reference strategies", loc="left", fontsize=_style.fs(10))
ax.legend(fontsize=_style.fs(6.5), frameon=False, loc="upper right", ncol=1)

# C: retention by hazard quartile
ax = fig.add_subplot(gs[2])
Lp = np.clip(b["log_odds"][:, -2], -8, 8)
hz = b["hazard_mean"][:, -2]
llr = b["llr"][:, -1]
q = np.arange(1, 5)


def ret(z):
    o = _retention_by_bin(z, Lp, llr, hz, 4, "x")
    return [o[f"x_retain_rel_q{j}"] for j in q]


ax.plot(q, ret(b["log_odds"][:, -1]), "o-", color=C_BAYES, lw=2, label="Bayes (gated)")
ax.plot(q, ret(leaky(b["llr"], 0.6)), "s-", color=C_LEAK, lw=1.5, label="leak λ = 0.6")
ax.plot(q, ret(leaky(b["llr"], 0.3)), "s-", color=C_LEAK2, lw=1.5, label="leak λ = 0.3")
ax.plot(q, ret(b["llr"][:, -1] + 1e-9 * np.random.default_rng(0).normal(size=len(llr))), "^-", color=C_LAST, lw=1.5,
        label="last evidence")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(q)
ax.set_xticklabels(["q1\nlow", "q2", "q3", "q4\nhigh"])
ax.set_xlabel("Bayes hazard estimate (quartile)")
ax.set_ylabel("retention of previous belief (b/a)")
ax.set_title("C  the gating diagnostic", loc="left", fontsize=_style.fs(10))
ax.set_ylim(-0.95, 0.85)
ax.legend(fontsize=_style.fs(6), frameon=False, loc="lower left", ncol=2, columnspacing=0.8, handlelength=1.5)
fig.savefig(OUT / "fig1_task.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT / "fig1_task.pdf", bbox_inches="tight")
print("wrote", OUT / "fig1_task.png", rows)
