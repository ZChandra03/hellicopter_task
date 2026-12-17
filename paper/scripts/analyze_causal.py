#!/usr/bin/env python3
"""Summarise causal tests (results/causal/sigma_k/causal_<stage>_<objective>.csv).

Random-direction controls are averaged per run (clamp_random*, clamp_rorth*).
Writes causal_summary.csv and causal_<objective>.png.

    python scripts/analyze_causal.py --sigma 1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import _path  # noqa: F401,E402
from helitask.data import sigma_key  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
a = ap.parse_args()
d_out = PAPER / "results" / "causal" / sigma_key(a.sigma)
frames = [pd.read_csv(f) for f in sorted(d_out.glob("causal_*_*.csv"))]
D = pd.concat(frames, ignore_index=True)
D["cond"] = D.condition.str.replace(r"clamp_random\d", "clamp_random", regex=True).str.replace(
    r"clamp_rorth\d", "clamp_rorth", regex=True)
D["gating_index"] = D.net_retain_rel_q1 - D.net_retain_rel_q4
M = ["acc_report", "acc_conflict", "agree_bayes", "agree_lastev", "acc_predict",
     "net_retain_rel_q1", "net_retain_rel_q4", "retain_all", "gating_index"]
R = D.groupby(["objective", "stage", "arch", "seed", "cond"])[M].mean().reset_index()
rows = []
for (obj, st, arch, cond), g in R.groupby(["objective", "stage", "arch", "cond"]):
    base = R[(R.objective == obj) & (R.stage == st) & (R.arch == arch) & (R.cond == "none")].set_index("seed")
    gg = g.set_index("seed")
    r = {"objective": obj, "stage": st, "arch": arch, "condition": cond, "n": len(g)}
    for m in M:
        r[m] = gg[m].median()
        if cond != "none":
            dd = (gg[m] - base[m].reindex(gg.index)).dropna()
            try:
                r[f"{m}_p_vs_none"] = wilcoxon(dd).pvalue if len(dd) >= 5 and (dd != 0).any() else np.nan
            except ValueError:
                r[f"{m}_p_vs_none"] = np.nan
    rows.append(r)
S = pd.DataFrame(rows)
S.to_csv(d_out / "causal_summary.csv", index=False)

# reference: an observer that knows the hazard is h* (fixed), same regression
from helitask.data import load_split  # noqa: E402
from helitask.observers import bayes_observer  # noqa: E402
from helitask.statespace import _retention_by_bin  # noqa: E402
_v = load_split(a.sigma, "val")
_b = bayes_observer(_v.evidence, a.sigma)
_llr = _b["llr"]
_Lprev = np.clip(_b["log_odds"][:, -2], -8, 8)
fixed_ref = {}
for h in np.round(np.arange(0.2, 0.81, 0.05), 2):
    L = np.zeros(len(_llr))
    for k in range(_llr.shape[1]):
        if k > 0:
            L = np.log(((1 - h) * np.exp(L) + h) / ((1 - h) + h * np.exp(L)))
        L = L + _llr[:, k]
    fixed_ref[h] = _retention_by_bin(L, _Lprev, _llr[:, -1], _b["hazard_mean"][:, -2], 1, "x")["x_retain_rel_q1"]
pd.Series(fixed_ref, name="retain_all_fixed_hazard_observer").to_csv(d_out / "fixed_hazard_observer_retention.csv")

# figure: joint objective, final stage
cols = {"gru": "#2a7de1", "lstm": "#f07030", "rnn": "#10b090"}
for obj in sorted(R.objective.unique()):
    F = R[(R.objective == obj)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    ax = axes[0]
    conds = ["none", "clamp_hazard", "clamp_belief", "clamp_rorth", "clamp_random"]
    x = np.arange(len(conds))
    for j, arch in enumerate(["gru", "lstm", "rnn"]):
        g = F[(F.arch == arch) & (F.stage == "final")]
        if not len(g):
            continue
        med = [g[g.cond == c].net_retain_rel_q4.median() for c in conds]
        ax.bar(x + (j - 1) * 0.27, med, width=0.25, color=cols[arch], label=arch)
        for k, c in enumerate(conds):
            v = g[g.cond == c].net_retain_rel_q4.values
            ax.scatter(np.full(len(v), x[k] + (j - 1) * 0.27), v, s=6, color="k", alpha=.5, zorder=3)
    ax.axhline(-0.34, color="red", ls=":", lw=1)
    ax.axhline(0, color="gray", lw=.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["none", "clamp\nhazard", "clamp\nbelief", "clamp random\n(orth.)", "clamp random\n(top-10 PCs)"], fontsize=8)
    ax.set_title("retention at high hazard (q4); red: Bayes", fontsize=9)
    ax.legend(fontsize=8)
    for k, (m, t) in enumerate((("retain_all", "retention (all trials) vs imposed hazard"),
                                ("acc_report", "report accuracy vs imposed hazard"))):
        ax = axes[k + 1]
        for arch in ["gru", "lstm", "rnn"]:
            g = F[(F.arch == arch) & (F.stage == "final") & F.cond.str.startswith("set_h=")]
            if not len(g):
                continue
            g = g.assign(h=g.cond.str.slice(6).astype(float))
            q = g.groupby("h")[m].quantile([.25, .5, .75]).unstack()
            ax.plot(q.index, q[0.5], "o-", color=cols[arch], label=arch)
            ax.fill_between(q.index, q[0.25], q[0.75], color=cols[arch], alpha=.15, lw=0)
            nb = F[(F.arch == arch) & (F.stage == "final") & (F.cond == "none")][m].median()
            ax.axhline(nb, color=cols[arch], ls="--", lw=.8)
        if m == "retain_all":
            ax.plot(list(fixed_ref), list(fixed_ref.values()), "k-", lw=1.5, label="observer told h = h*")
            ax.legend(fontsize=8)
        ax.set_xlabel("decoded hazard imposed at every step (h*)")
        ax.set_title(t + " (dashed: no intervention)", fontsize=9)
        ax.grid(alpha=.2)
    fig.suptitle(f"{sigma_key(a.sigma)}, {obj}, final networks: causal tests of the hazard axis", fontsize=10)
    fig.tight_layout()
    fig.savefig(d_out / f"causal_{obj}.png", dpi=130)
pd.set_option("display.width", 250)
show = ["objective", "stage", "arch", "condition", "n", "acc_report", "acc_conflict", "acc_predict",
        "net_retain_rel_q1", "net_retain_rel_q4", "retain_all", "net_retain_rel_q4_p_vs_none"]
print(S[show].round(3).to_string(index=False))
