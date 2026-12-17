#!/usr/bin/env python3
"""Figure 4: geometry of the two stages.

A-C  GRU seed 0 (joint, sigma = 1): final hidden states on the top PCs of the
     checkpoint, stage 1 coloured by Bayes belief, final coloured by belief and
     by Bayes hazard.
D    final states of the same network split into low- vs high-hazard trials
     (Bayes quartiles), coloured by belief: the belief fan collapses and
     crosses at high hazard.
E-G  across all seeds and architectures: held-out reconstruction, belief and
     hazard decoding from the top-k PCs, stage 1 (dashed) vs final (solid).

    python scripts/fig4_geometry.py --sigma 1 --seed 0 --arch gru
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import _path  # noqa: F401,E402
from helitask import statespace as ss  # noqa: E402
from helitask.data import load_split, sigma_key  # noqa: E402
from helitask.evaluation import EvalSet  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--arch", default="gru")
a = ap.parse_args()
sk = sigma_key(a.sigma)
OUT = PAPER / "results" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
cols = {"gru": "#2a7de1", "lstm": "#f07030", "rnn": "#10b090"}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
es = EvalSet(load_split(a.sigma, "val"), dev)
b = es.bayes
belief = np.clip(b["log_odds"][:, -1], -6, 6)
hz = b["hazard_mean"][:, -1]
T = pd.read_csv(PAPER / "results" / "statespace" / sk / "stage_table.csv")
T = T[T.objective == "joint"]
row = T[(T.arch == a.arch) & (T.seed == a.seed)].set_index("stage").epoch

d = PAPER / "results" / "runs" / sk / a.arch / "joint" / f"seed_{a.seed}"
cfg = json.loads((d / "config.json").read_text())
man = pd.read_csv(d / "manifest.csv")
model = TwoHeadRNN(a.arch, cfg["n_input"], cfg["n_rnn"]).to(dev)


def project(ep):
    i = (man.epoch - ep).abs().idxmin()
    model.load_state_dict(torch.load(d / man.file[i], map_location=dev))
    S = ss.full_states(model, es)
    mu, ev, V = ss.pca_fit(S)
    Z = (S[:, -1] - mu) @ V[:, :3]
    # orient PC1 so positive belief is to the right
    if np.corrcoef(Z[:, 0], belief)[0, 1] < 0:
        Z[:, 0] *= -1
    return Z, ev[:3] / ev.sum(), man.epoch[i]


Z1, f1, e1 = project(row["heuristic"])
Z2, f2, e2 = project(row["bayesian"])
# choose the final-stage PC (2 or 3) that carries hazard
r_h = [abs(np.corrcoef(Z2[:, j], hz)[0, 1]) for j in (1, 2)]
jh = 1 + int(np.argmax(r_h))
if np.corrcoef(Z2[:, jh], hz)[0, 1] < 0:
    Z2[:, jh] *= -1
jb = 2 if jh == 1 else 1

fig = plt.figure(figsize=(14, 7.2))
gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.55)
kw = dict(s=4, lw=0, rasterized=True)
ax = fig.add_subplot(gs[0, 0])
ax.scatter(Z1[:, 0], Z1[:, 1], c=belief, cmap="RdBu_r", vmin=-6, vmax=6, **kw)
ax.set_title(f"A  stage 1 (epoch {e1:.1f}): belief", loc="left", fontsize=9.5)
ax.set_xlabel(f"PC1 ({f1[0]:.0%})")
ax.set_ylabel(f"PC2 ({f1[1]:.0%})")
ax = fig.add_subplot(gs[0, 1])
sb = ax.scatter(Z2[:, 0], Z2[:, jh], c=belief, cmap="RdBu_r", vmin=-6, vmax=6, **kw)
plt.colorbar(sb, ax=ax, fraction=0.045, label="Bayes log-odds")
ax.set_title(f"B  final (epoch {e2:.0f}): belief", loc="left", fontsize=9.5)
ax.set_xlabel(f"PC1 ({f2[0]:.0%})")
ax.set_ylabel(f"PC{jh + 1} ({f2[jh]:.0%})")
ax = fig.add_subplot(gs[0, 2])
sc = ax.scatter(Z2[:, 0], Z2[:, jh], c=hz, cmap="Oranges", vmin=0.1, vmax=0.9, **kw)
ax.set_title("C  final: Bayes hazard", loc="left", fontsize=9.5)
ax.set_xlabel("PC1")
ax.set_ylabel(f"PC{jh + 1}")
plt.colorbar(sc, ax=ax, fraction=0.045, label="E[h]")
ax = fig.add_subplot(gs[0, 3])
qs = np.quantile(hz, [0.25, 0.75])
for m, mk, lab in ((hz <= qs[0], "o", "low hazard (q1)"), (hz >= qs[1], "^", "high hazard (q4)")):
    ax.scatter(Z2[m, 0], Z2[m, jb], c=belief[m], cmap="RdBu_r", vmin=-6, vmax=6, marker=mk, alpha=0.6, **kw)
    ax.scatter([], [], marker=mk, color="gray", s=15, label=lab)
ax.set_title("D  final, by hazard quartile", loc="left", fontsize=9.5)
ax.set_xlabel("PC1")
ax.set_ylabel(f"PC{jb + 1}")
ax.legend(fontsize=7, frameon=False, loc="lower right")
for ax in fig.axes:
    ax.grid(alpha=0.15)

ks = np.arange(1, 7)
for c, (pref, title) in enumerate((("recon_k", "E  held-out reconstruction"),
                                   ("dec_logodds_k", "F  belief R² from top-k PCs"),
                                   ("dec_hmean_k", "G  hazard R² from top-k PCs"))):
    ax = fig.add_subplot(gs[1, c])
    for arch in ["gru", "lstm", "rnn"]:
        for st, ls in (("heuristic", "--"), ("bayesian", "-")):
            Y = T[(T.arch == arch) & (T.stage == st)][[f"{pref}{k}" for k in ks]].values
            ax.plot(ks, np.median(Y, 0), ls, color=cols[arch], lw=2, marker="o", ms=3,
                    label=f"{arch.upper()} {'stage 1' if st == 'heuristic' else 'final'}")
    ax.set_xticks(ks)
    ax.set_xlabel("number of PCs (k)")
    ax.set_ylim(-0.05, 1.02)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.grid(alpha=0.15)
fig.axes[-1].legend(fontsize=6.5, frameon=False, loc="center right")
ax = fig.add_subplot(gs[1, 3])
for j, arch in enumerate(["gru", "lstm", "rnn"]):
    for i, st in enumerate(("heuristic", "bayesian")):
        v = T[(T.arch == arch) & (T.stage == st)].pr_full.values
        x = j + (i - 0.5) * 0.36
        ax.bar(x, np.median(v), width=0.34, color=cols[arch], alpha=0.45 if i == 0 else 1)
        ax.scatter(np.full(len(v), x), v, s=4, color="k", alpha=0.5, zorder=3)
ax.set_xticks(range(3))
ax.set_xticklabels(["GRU", "LSTM", "RNN"])
ax.set_title("H  participation ratio (light: stage 1)", loc="left", fontsize=9.5)
fig.suptitle(f"{sk}, joint objective. A–D: {a.arch.upper()} seed {a.seed}, final hidden states; "
             f"E–H: median over 10 seeds", fontsize=10)
fig.savefig(OUT / f"fig4_geometry_{sk}.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT / f"fig4_geometry_{sk}.pdf", bbox_inches="tight")
print("wrote", OUT / f"fig4_geometry_{sk}.png")
