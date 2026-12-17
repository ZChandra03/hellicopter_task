#!/usr/bin/env python3
"""Why do networks gate more strongly than the Bayesian observer at high noise?

At sigma = 3 final networks show more negative high-hazard retention than the
Bayesian observer (patching: about -0.17 vs -0.09). Candidate explanation: the
network gates on a hazard estimate that is *over-confident* (spread further from
0.5 than the Bayesian posterior mean, which shrinks toward 0.5 when evidence is
weak). Test: a family of plug-in observers that update the Bayesian belief
L_{K-1} with a hazard

    h_kappa = 0.5 + kappa * (E[h | e_1..K-1] - 0.5)      (clipped to [0.01, 0.99])

kappa = 1: certainty-equivalent Bayes; kappa > 1: over-confident hazard.
Also a sign-flip-rate observer (h = fraction of evidence sign changes).
For each sigma and architecture, kappa is fitted to the network's final
retention profile (4 hazard quartiles, joint objective, 10 seeds).

Writes results/overgating/{observer_profiles, kappa_fits}.csv and a figure.

    python scripts/analyze_overgating.py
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
OUT = PAPER / "results" / "overgating"
OUT.mkdir(parents=True, exist_ok=True)
KAPPAS = np.round(np.arange(0.0, 4.01, 0.05), 2)


def update(Lprev, h, llr):
    """Final log-odds after one hazard transition with rate h and the last sample."""
    p = 1 / (1 + np.exp(-Lprev))
    pp = (1 - h) * p + h * (1 - p)
    pp = np.clip(pp, 1e-9, 1 - 1e-9)
    return np.log(pp) - np.log(1 - pp) + llr


def profile(z, Lprev, llr, hz):
    o = _retention_by_bin(z, Lprev, llr, hz, 4, "x")
    return np.array([o[f"x_retain_rel_q{j}"] for j in range(1, 5)])


rows, fits = [], []
for s in (1, 2, 3):
    v = load_split(float(s), "val")
    b = bayes_observer(v.evidence, float(s))
    Lp = np.clip(b["log_odds"][:, -2], -8, 8)
    Lraw = b["log_odds"][:, -2]
    hz = b["hazard_mean"][:, -2]
    llr = b["llr"][:, -1]
    sg = np.sign(v.evidence[:, :-1])
    flip = (sg[:, 1:] != sg[:, :-1]).mean(1)
    prof = {"bayes": profile(b["log_odds"][:, -1], Lp, llr, hz),
            "flip_rate": profile(update(Lraw, np.clip(flip, 0.01, 0.99), llr), Lp, llr, hz)}
    kap = {}
    for k in KAPPAS:
        hk = np.clip(0.5 + k * (hz - 0.5), 0.01, 0.99)
        kap[k] = profile(update(Lraw, hk, llr), Lp, llr, hz)
    for name, p in prof.items():
        rows.append({"sigma": s, "observer": name, **{f"q{j + 1}": p[j] for j in range(4)}})
    for k in (1.0, 1.5, 2.0, 3.0):
        rows.append({"sigma": s, "observer": f"kappa={k}", **{f"q{j + 1}": kap[k][j] for j in range(4)}})
    T = pd.read_csv(PAPER / "results" / "statespace" / f"sigma_{s}" / "stage_table.csv")
    T = T[(T.objective == "joint") & (T.stage == "bayesian")]
    for arch in ["gru", "lstm", "rnn"]:
        for _, r in T[T.arch == arch].iterrows():
            net = np.array([r[f"net_retain_rel_q{j}"] for j in range(1, 5)])
            sse = {k: float(np.sum((kap[k] - net) ** 2)) for k in KAPPAS}
            kbest = min(sse, key=sse.get)
            # also allow an overall scale on retention (networks under-retain at low hazard)
            fits.append({"sigma": s, "arch": arch, "seed": int(r.seed), "kappa": kbest, "sse": sse[kbest],
                         "sse_kappa1": sse[1.0], "sse_flip": float(np.sum((prof["flip_rate"] - net) ** 2)),
                         **{f"net_q{j + 1}": net[j] for j in range(4)}})
P = pd.DataFrame(rows)
F = pd.DataFrame(fits)
P.to_csv(OUT / "observer_profiles.csv", index=False)
F.to_csv(OUT / "kappa_fits.csv", index=False)
pd.set_option("display.width", 200)
print(P.round(3).to_string(index=False))
S = F.groupby(["sigma", "arch"]).agg(kappa_med=("kappa", "median"), kappa_q25=("kappa", lambda x: x.quantile(.25)),
                                     kappa_q75=("kappa", lambda x: x.quantile(.75)),
                                     frac_kappa_gt1=("kappa", lambda x: (x > 1).mean()),
                                     sse_fit=("sse", "median"), sse_k1=("sse_kappa1", "median"),
                                     sse_flip=("sse_flip", "median"), n=("kappa", "size"))
S.to_csv(OUT / "kappa_summary.csv")
print(S.round(3).to_string())

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
cols = {"gru": "#2a7de1", "lstm": "#f07030", "rnn": "#10b090"}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
q = np.arange(1, 5)
for ax, s in zip(axes, (1, 2, 3)):
    for arch in cols:
        Y = F[(F.sigma == s) & (F.arch == arch)][[f"net_q{j}" for j in q]].values
        ax.plot(q, np.median(Y, 0), "o-", color=cols[arch], lw=2, label=arch.upper())
    for name, ls, col in (("bayes", "-", "#c0392b"), ("kappa=2.0", "--", "#c0392b"), ("flip_rate", ":", "#555555")):
        r = P[(P.sigma == s) & (P.observer == name)][[f"q{j}" for j in q]].values[0]
        ax.plot(q, r, ls, color=col, lw=1.5, label={"bayes": "Bayes", "kappa=2.0": "over-confident hazard (κ=2)",
                                                    "flip_rate": "sign-flip-rate hazard"}[name])
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(q)
    ax.set_xticklabels(["q1", "q2", "q3", "q4"])
    ax.set_title(f"σ = {s}", loc="left")
    ax.set_xlabel("Bayes hazard quartile")
axes[0].set_ylabel("retention of previous belief")
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "overgating_profiles.png", dpi=150)
print("wrote", OUT)
