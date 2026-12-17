#!/usr/bin/env python3
"""Summarise dynamics.csv (slow modes) across seeds: event-aligned to the
hazard transition (t50 of acc_predict; report-only runs: t50 of prior_weight)
and heuristic-vs-final stage table.

    python scripts/analyze_dynamics.py --sigma 1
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
sk = sigma_key(a.sigma)
tt = pd.read_csv(PAPER / "results" / "transitions" / sk / "transition_times.csv")
out = PAPER / "results" / "dynamics" / sk
out.mkdir(parents=True, exist_ok=True)
rows = []
for f in sorted((PAPER / "results" / "runs" / sk).glob("*/*/seed_*/dynamics.csv")):
    arch, obj, seed = f.parts[-4], f.parts[-3], int(f.parts[-2].split("_")[1])
    d = pd.read_csv(f)
    metric = "prior_weight" if obj == "report" else "acc_predict"
    q = tt.query("arch==@arch and objective==@obj and seed==@seed and metric==@metric")
    t50 = q.t50.iloc[0] if len(q) else np.nan
    t20 = q.t20.iloc[0] if len(q) else np.nan
    d["arch"], d["objective"], d["seed"], d["t50"], d["t20"] = arch, obj, seed, t50, t20
    d["rel_epoch"] = d.epoch - t50
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
D.to_csv(out / "dynamics_all.csv", index=False)

M = ["null_lam1", "null_lam2", "cycle_lam1", "cycle_lam2", "cycle_n_above_0.9", "null_n_above_0.99",
     "cycle_v1_cos_haz", "cycle_v1_cos_belief", "cycle_v1_cos_rep", "null_v1_cos_haz"]
# stage table: heuristic = nearest ckpt to max(1, t20-1) (lastev_joint: use own t20 of acc_predict), final = last
st = []
for (arch, obj, seed), g in D.groupby(["arch", "objective", "seed"]):
    eh = max(1.0, (g.t20.iloc[0] - 1) if np.isfinite(g.t20.iloc[0]) else 3.0)
    h = g.iloc[(g.epoch - eh).abs().argmin()]
    fz = g.iloc[g.epoch.argmax()]
    for stage, r in (("heuristic", h), ("bayesian", fz)):
        st.append({"arch": arch, "objective": obj, "seed": seed, "stage": stage, "epoch": r.epoch, **{m: r[m] for m in M}})
S = pd.DataFrame(st)
S.to_csv(out / "stage_table.csv", index=False)
summ = []
for (arch, obj), g in S.groupby(["arch", "objective"]):
    p = g.pivot(index="seed", columns="stage")
    for m in M:
        h, b = p[(m, "heuristic")], p[(m, "bayesian")]
        try:
            pv = wilcoxon(h, b).pvalue if len(h) >= 5 and (h != b).any() else np.nan
        except ValueError:
            pv = np.nan
        summ.append({"arch": arch, "objective": obj, "metric": m, "n": len(h),
                     "heur_med": h.median(), "heur_q1": h.quantile(.25), "heur_q3": h.quantile(.75),
                     "bayes_med": b.median(), "bayes_q1": b.quantile(.25), "bayes_q3": b.quantile(.75), "p": pv})
pd.DataFrame(summ).to_csv(out / "stage_summary.csv", index=False)

# aligned figure (joint objective)
J = D[D.objective == "joint"].copy()
J["bin"] = (J.rel_epoch * 2).round() / 2
J = J[(J.bin >= -6) & (J.bin <= 12)]
cols = {"gru": "#2a7de1", "lstm": "#f07030", "rnn": "#10b090"}
panels = [("cycle_lam1", "slowest |λ| of one evidence cycle"), ("cycle_lam2", "2nd |λ| of one evidence cycle"),
          ("cycle_v1_cos_haz", "|cos| slowest mode vs hazard decoder"),
          ("cycle_v1_cos_belief", "|cos| slowest mode vs belief decoder")]
fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.4))
for ax, (m, title) in zip(axes, panels):
    for arch, g in J.groupby("arch"):
        q = g.groupby("bin")[m].quantile([.25, .5, .75]).unstack()
        ax.plot(q.index, q[0.5], color=cols[arch], lw=2, label=arch)
        ax.fill_between(q.index, q[0.25], q[0.75], color=cols[arch], alpha=.15, lw=0)
    ax.axvline(0, color="gray", ls="--", lw=.8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("epochs from hazard-accuracy t50")
    ax.grid(alpha=.2)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "aligned_dynamics_joint.png", dpi=130)
pd.set_option("display.width", 250)
print(pd.DataFrame(summ).round(3).to_string(index=False))
