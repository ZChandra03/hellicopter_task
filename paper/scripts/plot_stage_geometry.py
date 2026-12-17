#!/usr/bin/env python3
"""Illustrative state-space pictures of the heuristic vs the Bayesian stage.

For one seed per architecture (joint objective): hidden states after the last
evidence item, projected on the top PCs of that checkpoint, colored by the
Bayesian belief (log-odds, diverging) and by the Bayesian hazard estimate
(sequential). Also: evidence-step trajectories of a few trials in the PC1-PC2
plane.

    python scripts/plot_stage_geometry.py --sigma 1 --seed 0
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
ap.add_argument("--objective", default="joint")
a = ap.parse_args()
sk = sigma_key(a.sigma)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
es = EvalSet(load_split(a.sigma, "val"), dev)
b = es.bayes
belief = np.clip(b["log_odds"][:, -1], -6, 6)
hz = b["hazard_mean"][:, -1]
tt = pd.read_csv(PAPER / "results" / "transitions" / sk / "transition_times.csv")
out = PAPER / "results" / "statespace" / sk
archs = ["gru", "lstm", "rnn"]
fig, axes = plt.subplots(len(archs), 4, figsize=(17, 4.0 * len(archs)))
for r, arch in enumerate(archs):
    d = PAPER / "results" / "runs" / sk / arch / a.objective / f"seed_{a.seed}"
    cfg = json.loads((d / "config.json").read_text())
    man = pd.read_csv(d / "manifest.csv")
    q = tt.query("arch==@arch and objective==@a.objective and seed==@a.seed and metric=='acc_predict'")
    e_h = max(1.0, q.t20.iloc[0] - 1)
    model = TwoHeadRNN(arch, cfg["n_input"], cfg["n_rnn"]).to(dev)
    for c, (stage, ep) in enumerate((("heuristic", e_h), ("Bayesian", man.epoch.max()))):
        i = (man.epoch - ep).abs().idxmin()
        model.load_state_dict(torch.load(d / man.file[i], map_location=dev))
        S = ss.full_states(model, es)
        mu, ev, V = ss.pca_fit(S)
        Z = (S[:, -1] - mu) @ V[:, :3]
        frac = ev[:3] / ev.sum()
        ax = axes[r, 2 * c]
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=belief, cmap="RdBu_r", vmin=-6, vmax=6, s=5, lw=0)
        ax.set_title(f"{arch.upper()} {stage} (epoch {man.epoch[i]:.1f}): colour = Bayes belief", fontsize=9)
        ax.set_xlabel(f"PC1 ({frac[0]:.0%})")
        ax.set_ylabel(f"PC2 ({frac[1]:.0%})")
        if c == 1:
            plt.colorbar(sc, ax=ax, fraction=0.04, label="log-odds")
        ax = axes[r, 2 * c + 1]
        sc = ax.scatter(Z[:, 0], Z[:, 2] if stage == "Bayesian" else Z[:, 1], c=hz, cmap="Oranges", vmin=0.1, vmax=0.9, s=5, lw=0)
        ax.set_title(f"{arch.upper()} {stage}: colour = Bayes hazard", fontsize=9)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC3" if stage == "Bayesian" else "PC2")
        if c == 1:
            plt.colorbar(sc, ax=ax, fraction=0.04, label="E[h]")
        for ax in axes[r, 2 * c: 2 * c + 2]:
            ax.grid(alpha=0.15)
fig.suptitle(f"{sk}, {a.objective}, seed {a.seed}: final hidden states on the top PCs of each checkpoint "
             f"(states at all timesteps define the PCs)", fontsize=11)
fig.tight_layout()
fig.savefig(out / f"stage_geometry_seed{a.seed}.png", dpi=130)
print("wrote", out / f"stage_geometry_seed{a.seed}.png")
