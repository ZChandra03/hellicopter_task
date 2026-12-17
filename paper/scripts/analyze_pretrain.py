#!/usr/bin/env python3
"""Hazard-blind pre-training as a structural prior (direction 7 of LIT_NOTES.md).

Runs: joint objective at σ = 1 after P epochs of report-only pre-training on a
hazard-blind task (train.py `pre_task`):

* ``lastev``: report the sign of the last sample, on all trials;
* ``lowh``: report the true final state, on trials with hazard < 0.2 only (a
  stable world, where integrating everything is close to optimal).

Baseline: the ordinary joint runs (P = 0), same seeds and initial weights.

For each run and checkpoints every 0.5 epoch up to 15, then every epoch, after
the switch to the joint objective: retention q1..q4 (statespace.gating), full-state
hazard R² (cross-validated ridge on the Bayes hazard mean, items 6–19), report
and hazard accuracy. Events as in analyze_stage_order.py, in epochs after the switch:
t_integrate (q1 > 0.1), t_hazard (R² > 0.5), t_gate (q4 < −0.2 and q1 > 0.05,
two checkpoints).

    python scripts/analyze_pretrain.py --seeds 0 1 2 3 4
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import _path  # noqa: F401,E402
import _style  # noqa: E402
from helitask import statespace as ss  # noqa: E402
from helitask.data import load_split, sigma_key  # noqa: E402
from helitask.evaluation import EvalSet, evaluate  # noqa: E402
from helitask.features import cv_ridge_r2  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)
dev = torch.device("cuda")
es = EvalSet(load_split(a.sigma, "val"), dev)
B = es.bayes
idx = es.ev_idx
K = len(idx)
N = len(es.x)
folds = np.repeat((np.arange(N) % 5)[:, None], K - 6, axis=1).reshape(-1)
HZ = B["hazard_mean"][:, 5:K - 1].reshape(-1)
R = Path(__file__).resolve().parents[1] / "results"
runs = R / "runs" / sigma_key(a.sigma)
out = R / "pretrain" / sigma_key(a.sigma)
out.mkdir(parents=True, exist_ok=True)


def conditions(arch):
    c = ["joint"]
    for d in sorted((runs / arch).glob("joint_pre-*")):
        c.append(d.name)
    return c


for arch in a.arch:
    for cond in conditions(arch):
        for seed in a.seeds:
            d = runs / arch / cond / f"seed_{seed}"
            f = out / f"{arch}_{cond}_seed{seed}.csv"
            if not (d / "done.json").exists() or (f.exists() and not a.force):
                continue
            cfg = json.loads((d / "config.json").read_text())
            man = pd.read_csv(d / "manifest.csv")
            want = list(np.arange(0, 15.01, 0.5)) + list(range(16, int(man.epoch.max()) + 1))
            steps = sorted({int(man.step.iloc[(man.epoch - w).abs().idxmin()]) for w in want})
            model = TwoHeadRNN(arch, cfg["n_input"], cfg["n_rnn"]).to(dev)
            rows = []
            for st in steps:
                model.load_state_dict(torch.load(d / f"ckpt/step_{st:06d}.pt", map_location=dev))
                S = ss.full_states(model, es)
                X = S[:, idx[5:K - 1]].reshape(-1, S.shape[-1]).astype(np.float64)
                g = ss.gating(model, es)
                ev = evaluate(model, es)
                rows.append({"arch": arch, "cond": cond, "seed": seed, "epoch": st / cfg["steps_per_epoch"],
                             "hazard_r2": cv_ridge_r2(X, HZ, folds), "acc_report": ev["acc_report"],
                             "acc_predict": ev["acc_predict"], "acc_conflict": ev["acc_report_conflict"],
                             **{f"q{j}": g[f"net_retain_rel_q{j}"] for j in range(1, 5)}})
            pd.DataFrame(rows).to_csv(f, index=False)
            print(arch, cond, seed, flush=True)

df = pd.concat([pd.read_csv(f) for f in sorted(out.glob("*_seed*.csv"))], ignore_index=True)
df = df[df.seed.isin(a.seeds)]


def first(ep, cond, persist=2):
    cond = np.asarray(cond, bool)
    for i in range(len(cond) - persist + 1):
        if cond[i:i + persist].all():
            return float(ep[i])
    return np.nan


ev = []
for (arch, cond, seed), g in df.groupby(["arch", "cond", "seed"]):
    g = g.sort_values("epoch")
    e = g.epoch.values
    m = re.match(r"joint_pre-(\w+?)(\d+(?:\.\d+)?)$", cond)
    late = g[g.epoch >= g.epoch.max() - 5]
    ev.append({"arch": arch, "cond": cond, "seed": seed,
               "pre_task": m.group(1) if m else "none", "pre_epochs": float(m.group(2)) if m else 0.0,
               "start_q1": g.q1.iloc[0], "start_q4": g.q4.iloc[0], "start_hazard_r2": g.hazard_r2.iloc[0],
               "start_acc": g.acc_report.iloc[0],
               "t_integrate": first(e, g.q1.values > 0.1), "t_hazard": first(e, g.hazard_r2.values > 0.5, 1),
               "t_gate": first(e, (g.q4.values < -0.2) & (g.q1.values > 0.05)),
               **{f"final_{c}": float(late[c].mean()) for c in ["q1", "q4", "hazard_r2", "acc_report", "acc_conflict"]}})
ev = pd.DataFrame(ev)
ev = ev[~ev.cond.str.endswith("lowh10")]   # single-seed pilot run, not part of the design
ev.to_csv(out / "events.csv", index=False)


def med(x):
    x = np.asarray(x, float)
    n = int(np.sum(~np.isnan(x)))
    x = x[~np.isnan(x)]
    return "n/a" if not n else f"{np.median(x):.2f} [{np.percentile(x, 25):.2f}, {np.percentile(x, 75):.2f}] (n={n})"


CENS = 31.0   # a run that never reaches an event within 30 epochs is ranked after every run that does
boot_rng = np.random.default_rng(0)


def paired(cond_t, base_t):
    """Paired comparison of event times, same seeds. Never-reached events are censored at CENS
    (later than any observed time), which keeps them in a rank test without inventing a value."""
    x = cond_t.fillna(CENS).values
    y = base_t.reindex(cond_t.index).fillna(CENS).values
    d = x - y
    n = len(d)
    p = wilcoxon(d, zero_method="wilcox").pvalue if np.any(d != 0) else 1.0
    bs = np.median(d[boot_rng.integers(0, n, size=(5000, n))], axis=1)
    return {"n": n, "median": float(np.median(d)), "ci_lo": float(np.percentile(bs, 2.5)),
            "ci_hi": float(np.percentile(bs, 97.5)), "earlier": int((d < 0).sum()), "later": int((d > 0).sum()),
            "tied": int((d == 0).sum()), "p": float(p),
            "censored": int(np.isnan(cond_t.values).sum() + np.isnan(base_t.reindex(cond_t.index).values).sum())}


# paired statistics for every architecture x condition x event, Holm-corrected within (architecture, event)
st = []
for arch in a.arch:
    base = ev[(ev.arch == arch) & (ev.cond == "joint")].set_index("seed")
    for event in ["t_hazard", "t_gate"]:
        rows = []
        for cond, e in ev[(ev.arch == arch) & (ev.cond != "joint")].groupby("cond"):
            if re.search(r"lowh10$", cond):
                continue
            e = e.set_index("seed")
            rows.append({"arch": arch, "cond": cond, "event": event, **paired(e[event], base[event])})
        if not rows:
            continue
        order = np.argsort([r["p"] for r in rows])
        m, run = len(rows), 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (m - rank) * rows[i]["p"]))
            rows[i]["p_holm"] = run
        st += rows
st = pd.DataFrame(st)
st.to_csv(out / "paired_stats.csv", index=False)

L = [f"# Hazard-blind pre-training, {sigma_key(a.sigma)} (auto-generated by analyze_pretrain.py)\n",
     "Times are epochs after the switch to the joint objective. Paired differences against the baseline "
     "(same seed, same initial weights): median Δ with a 95% bootstrap CI over seeds, seed counts "
     "earlier/later/tied, two-sided Wilcoxon signed-rank p, and Holm-corrected p across the four "
     f"pre-training conditions (per architecture and event). A run that never reaches the event within 30 "
     f"epochs is censored at {CENS:g} (ranked after every observed time).\n"]
for arch in a.arch:
    L.append(f"\n## {arch}\n")
    L.append("| condition | n | start q1/q4 | start hazard R² | t_hazard | t_gate | gated | final q1 | final q4 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for cond, e in ev[ev.arch == arch].groupby("cond", sort=False):
        L.append(f"| {cond} | {len(e)} | {e.start_q1.median():+.2f}/{e.start_q4.median():+.2f} | "
                 f"{e.start_hazard_r2.median():.2f} | {med(e.t_hazard)} | {med(e.t_gate)} | "
                 f"{int(e.t_gate.notna().sum())}/{len(e)} | {med(e.final_q1)} | {med(e.final_q4)} |")
    sa = st[st.arch == arch] if len(st) else st
    if len(sa):
        L.append("\n| condition | event | median Δ [95% CI] | earlier/later/tied | censored | p | p (Holm) |")
        L.append("|---|---|---|---|---|---|---|")
        for _, r in sa.sort_values(["event", "cond"]).iterrows():
            L.append(f"| {r.cond} | {r.event} | {r['median']:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | "
                     f"{r.earlier}/{r.later}/{r.tied} | {r.censored} | {r.p:.4f} | {r.p_holm:.4f} |")
(out / "RESULTS_auto.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))

# ------------------------------------------------------------------ figure
_style.apply(13)
_m = TwoHeadRNN("gru", 2, 128).to(dev)
BG = ss.gating(_m, es)   # contains the Bayesian observer's retention on the same trials
nseed = df.groupby(["arch", "cond"]).seed.nunique().max()
conds = ["joint", "joint_pre-lastev5", "joint_pre-lastev15", "joint_pre-lowh5", "joint_pre-lowh15"]
labels = ["no pre-training", "last-evidence, 5 ep", "last-evidence, 15 ep", "stable world, 5 ep", "stable world, 15 ep"]
cols = ["#000000", "#9ecae1", "#08519c", "#fdae6b", "#a63603"]
fig = plt.figure(figsize=(13, 12))
gs = fig.add_gridspec(4, len(a.arch), height_ratios=[1, 1, 1, 1.1], hspace=0.42)
axes = np.empty((4, len(a.arch)), dtype=object)
for j in range(len(a.arch)):
    for i in range(3):
        axes[i, j] = fig.add_subplot(gs[i, j], sharex=axes[0, j] if i else None)
        if i < 2:
            plt.setp(axes[i, j].get_xticklabels(), visible=False)
    axes[3, j] = fig.add_subplot(gs[3, j])
for j, arch in enumerate(a.arch):
    for cond, lab, col in zip(conds, labels, cols):
        sub = df[(df.arch == arch) & (df.cond == cond)]
        if not len(sub):
            continue
        grid = np.arange(0, 30.01, 0.5)
        for i, c in enumerate(["hazard_r2", "q1", "q4"]):
            Y = np.array([np.interp(grid, g.sort_values("epoch").epoch, g.sort_values("epoch")[c])
                          for _, g in sub.groupby("seed")])
            axes[i, j].plot(grid, np.median(Y, 0), color=col, label=lab)
    axes[0, j].set_title(arch.upper(), fontsize=_style.fs(10))
    for i in (1, 2):
        axes[i, j].axhline(0, color="k", lw=0.5)
    axes[1, j].axhline(BG["bayes_retain_rel_q1"], color="k", ls="--", lw=0.8)
    axes[2, j].axhline(BG["bayes_retain_rel_q4"], color="k", ls="--", lw=0.8)
# bottom row: paired change in gating onset, one dot per seed (open = never gated, placed at the censoring value)
for j, arch in enumerate(a.arch):
    ax = axes[3, j]
    base = ev[(ev.arch == arch) & (ev.cond == "joint")].set_index("seed").t_gate
    for k, (cond, col) in enumerate(zip(conds[1:], cols[1:])):
        e = ev[(ev.arch == arch) & (ev.cond == cond)].set_index("seed").t_gate
        if not len(e):
            continue
        b = base.reindex(e.index)
        d = e.fillna(CENS) - b.fillna(CENS)
        cens = (e.isna() | b.isna()).values
        x = k + np.linspace(-0.18, 0.18, len(d))
        ax.scatter(x[~cens], d.values[~cens], s=22, color=col, zorder=3)
        ax.scatter(x[cens], d.values[cens], s=22, facecolors="none", edgecolors=col, zorder=3)
        ax.hlines(np.median(d), k - 0.3, k + 0.3, color="k", lw=1.5, zorder=4)
        r = st[(st.arch == arch) & (st.cond == cond) & (st.event == "t_gate")]
        if len(r):
            ph = r.p_holm.iloc[0]
            ax.text(k, 1.01, "**" if ph < 0.01 else "*" if ph < 0.05 else "n.s.", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=_style.fs(8))
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["last ev.\n5", "last ev.\n15", "stable\n5", "stable\n15"], fontsize=_style.fs(7.5))
axes[3, 0].set_ylabel("Δ gating onset vs own\nbaseline seed (epochs)")
axes[0, 0].set_ylabel("hazard R² (full state)")
axes[1, 0].set_ylabel("retention, low hazard (q1)")
axes[2, 0].set_ylabel("retention, high hazard (q4)")
axes[0, -1].legend(fontsize=_style.fs(7.5), frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
axes[2, len(a.arch) // 2].set_xlabel(f"epochs after the switch to the joint objective (median of {nseed} seeds; "
                                     "dashed: Bayes)", fontsize=_style.fs(8))

fig.savefig(out / "pretrain_curves.png", dpi=150, bbox_inches="tight")
for ext in ("png", "pdf"):
    fig.savefig(R / "figures" / f"fig11_pretrain_{sigma_key(a.sigma)}.{ext}", dpi=200, bbox_inches="tight")
