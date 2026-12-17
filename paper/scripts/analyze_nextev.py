#!/usr/bin/env python3
"""Self-supervised next-evidence networks: do the same stages appear without labels?

For each nextev run and checkpoints every 0.5 epoch to 15, then every epoch:

* loss: next-evidence negative log predictive density (Bayes optimum and the
  uninformed predictor z = 0 given for reference);
* corr_bayes: correlation of the logit after items 1..K-1 with the Bayesian
  predictive log-odds of the next item (prior_log_odds[k+1]);
* corr_llr: the same with the llr of the current item alone (the
  hazard-blind last-evidence predictor; near 0 because the hazard prior is
  symmetric about 0.5, so a hazard-blind predictor is worthless here);
* w_recent, w_prior: regress the logits after items 6..19 on (1 − 2h)·llr_k and
  (1 − 2h)·prior_k (h: Bayes hazard mean after item k; prior_k: Bayes
  predictive log-odds before item k), a linearisation of the Bayesian
  predictive log-odds; both weights are divided by the Bayesian observer's own
  regression weights (1 = Bayes). w_recent is the weight on the newest item,
  w_prior the weight on the hazard-transformed older evidence;
* hazard R²: cross-validated ridge R² of the Bayesian hazard mean from the full
  state at items 6..19 (trial-grouped folds);
* retention q1..q4 (secondary; unstable when the llr weight is near 0, as on
  the plateau, and ill-defined in q2-q3 where 1 - 2h is near 0): regress the logit after item K−1 (which predicts item K) on
  llr_{K−1} and L_{K−2} within quartiles of the Bayes hazard mean after item
  K−2; retention = coef(L)/coef(llr). The Bayes reference is the same
  regression on prior_log_odds[:, K−1], the exact Bayesian predictive log-odds
  of item K. Locally the ratio equals that of the posterior regression used for
  the supervised networks (the outer hazard transform cancels in the ratio).

Events as in analyze_stage_order.py: t_integrate (q1 > 0.1), t_invert (q4 < −0.2),
t_gate (q4 < −0.2 and q1 > 0.05), each held for two checkpoints; t_hazard
(R² > 0.5); also t_bayes (corr_bayes > 0.85, two checkpoints).

    python scripts/analyze_nextev.py --sigma 1
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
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
from helitask.evaluation import EvalSet  # noqa: E402
from helitask.features import cv_ridge_r2  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402
from helitask.objectives import nextev_loss  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
ap.add_argument("--objective", default="nextev", choices=["nextev", "nextpred"])
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
torch.set_num_threads(1)
dev = torch.device("cuda")
es = EvalSet(load_split(a.sigma, "val"), dev)
B = es.bayes
idx = es.ev_idx
K = len(idx)
R = Path(__file__).resolve().parents[1] / "results"
runs = R / "runs" / sigma_key(a.sigma)
out = R / "nextev" / sigma_key(a.sigma) / a.objective
out.mkdir(parents=True, exist_ok=True)
pred = np.clip(B["prior_log_odds"][:, 1:], -20, 20)          # predictive log-odds of items 2..K
POS = idx[:-1] if a.objective == "nextev" else idx[1:] - 1      # readout step of the prediction of item k+1
KK = np.arange(5, K - 1)                                        # items 6..19 (0-based 5..18) for the feature regression
F1 = ((1 - 2 * B["hazard_mean"][:, KK]) * B["llr"][:, KK]).ravel()
F2 = ((1 - 2 * B["hazard_mean"][:, KK]) * np.clip(B["prior_log_odds"][:, KK], -20, 20)).ravel()
AF = np.column_stack([F1, F2, np.ones(F1.size)])


def feat(zk):
    """zk: (N, K-1) predictions; regress z on (1-2h)·llr_k and (1-2h)·prior_k."""
    y = zk[:, KK].ravel()
    c, *_ = np.linalg.lstsq(AF, y, rcond=None)
    r2 = 1 - np.var(y - AF @ c) / np.var(y)
    return c[0], c[1], r2
llr = B["llr"]
nxt = es.x[:, idx[1:], 0]
Lprev = np.clip(B["log_odds"][:, K - 3], -8, 8)
llr_K1 = llr[:, K - 2]
hz_q = B["hazard_mean"][:, K - 3]
edges = np.quantile(hz_q, np.linspace(0, 1, 5))
qbin = np.clip(np.searchsorted(edges, hz_q, side="right") - 1, 0, 3)
N = len(es.x)
folds = np.repeat((np.arange(N) % 5)[:, None], K - 6, axis=1).reshape(-1)
HZ = B["hazard_mean"][:, 5:K - 1].reshape(-1)


def retention(z):
    r = []
    for j in range(4):
        m = qbin == j
        A = np.column_stack([Lprev[m], llr_K1[m], np.ones(m.sum())])
        c, *_ = np.linalg.lstsq(A, z[m], rcond=None)
        r.append(c[0] / c[1])
    return r


bayes_ret = retention(B["prior_log_odds"][:, K - 1])
bayes_feat = feat(pred)
with torch.no_grad():
    base = {"loss_bayes": float(nextev_loss(torch.tensor(pred, dtype=torch.float32, device=dev), nxt, a.sigma)),
            "loss_zero": float(nextev_loss(torch.zeros_like(nxt), nxt, a.sigma))}
(out / "bayes_reference.json").write_text(json.dumps({**base, "retention_q1_q4": bayes_ret,
                                                      "feat_a_b_r2": list(bayes_feat)}, indent=2))

for arch in a.arch:
    for seed in a.seeds:
        d = runs / arch / a.objective / f"seed_{seed}"
        f = out / f"{arch}_seed{seed}.csv"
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
            model.eval()
            with torch.no_grad():
                z = torch.cat([model(es.x[i:i + 250])[0] for i in range(0, N, 250)])[:, POS]
                loss = float(nextev_loss(z, nxt, a.sigma))
            z = z.cpu().numpy().astype(np.float64)
            S = ss.full_states(model, es)
            X = S[:, idx[5:K - 1]].reshape(-1, S.shape[-1]).astype(np.float64)
            ret = retention(z[:, K - 2])
            fa, fb, fr2 = feat(z)
            rows.append({"arch": arch, "seed": seed, "step": st, "epoch": st / cfg["steps_per_epoch"], "loss": loss,
                         "corr_bayes": float(np.corrcoef(z.ravel(), pred.ravel())[0, 1]),
                         "corr_llr": float(np.corrcoef(z.ravel(), llr[:, :-1].ravel())[0, 1]),
                         "hazard_r2": cv_ridge_r2(X, HZ, folds),
                         "w_recent": fa / bayes_feat[0], "w_prior": fb / bayes_feat[1], "feat_r2": fr2,
                         **{f"ret_q{j + 1}": ret[j] for j in range(4)}})
        pd.DataFrame(rows).to_csv(f, index=False)
        print(arch, seed, flush=True)

# ------------------------------------------------------------------ summary
df = pd.concat([pd.read_csv(f) for f in sorted(out.glob("*_seed*.csv"))], ignore_index=True)


def first(ep, cond, persist=2):
    cond = np.asarray(cond, bool)
    for i in range(len(cond) - persist + 1):
        if cond[i:i + persist].all():
            return float(ep[i])
    return np.nan


ev = []
for (arch, seed), g in df.groupby(["arch", "seed"]):
    g = g.sort_values("epoch")
    e = g.epoch.values
    late = g[g.epoch >= g.epoch.max() - 5]
    ev.append({"arch": arch, "seed": seed,
               "t_integrate": first(e, g.ret_q1.values > 0.1), "t_invert": first(e, g.ret_q4.values < -0.2),
               "t_gate": first(e, (g.ret_q4.values < -0.2) & (g.ret_q1.values > 0.05)),
               "t_hazard": first(e, g.hazard_r2.values > 0.5, 1), "t_bayes": first(e, g.corr_bayes.values > 0.85),
               "t_prior": first(e, g.w_prior.values > 0.5), "t_recent": first(e, g.w_recent.values > 0.5),
               "plateau_w_recent": float(g[(g.epoch >= 2) & (g.epoch <= 4)].w_recent.median()),
               "plateau_w_prior": float(g[(g.epoch >= 2) & (g.epoch <= 4)].w_prior.median()),
               "plateau_corr_bayes": float(g[(g.epoch >= 2) & (g.epoch <= 4)].corr_bayes.median()),
               "plateau_corr_llr": float(g[(g.epoch >= 2) & (g.epoch <= 4)].corr_llr.median()),
               **{f"final_{c}": float(late[c].mean()) for c in ["loss", "corr_bayes", "corr_llr", "hazard_r2",
                                                                  "ret_q1", "ret_q4", "w_recent", "w_prior"]}})
ev = pd.DataFrame(ev)
ev.to_csv(out / "events.csv", index=False)


def med(x):
    x = np.asarray(x, float)
    n = np.sum(~np.isnan(x))
    x = x[~np.isnan(x)]
    return "n/a" if not n else f"{np.median(x):.2f} [{np.percentile(x, 25):.2f}, {np.percentile(x, 75):.2f}] (n={n})"


def lag(x, y):
    dd = np.asarray(x, float) - np.asarray(y, float)
    dd = dd[~np.isnan(dd)]
    if len(dd) < 3:
        return "n/a"
    p = wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
    return f"{np.median(dd):+.2f} (positive in {np.mean(dd > 0):.0%}, n={len(dd)}, p={p:.3f})"


L = [f"# Self-supervised next-evidence networks, {sigma_key(a.sigma)} (auto-generated by analyze_nextev.py)\n",
     f"Bayes reference: loss {base['loss_bayes']:.4f} (uninformed z = 0: {base['loss_zero']:.4f}); "
     f"retention q1/q4 {bayes_ret[0]:+.2f}/{bayes_ret[3]:+.2f} (q2, q3 ill-defined for predictions); "
     f"feature weights a (recent item) {bayes_feat[0]:.3f}, b (prior) {bayes_feat[1]:.3f}, R² {bayes_feat[2]:.3f}. "
     "w_recent, w_prior below are the network's a, b divided by these.\n"]
for arch in a.arch:
    e = ev[ev.arch == arch]
    if not len(e):
        continue
    L.append(f"\n## {arch} (n = {len(e)})\n")
    for c in ["t_hazard", "t_prior", "t_recent", "t_bayes", "t_integrate", "t_invert", "t_gate",
              "plateau_corr_bayes", "plateau_w_recent", "plateau_w_prior",
              "final_loss", "final_corr_bayes", "final_hazard_r2", "final_w_recent", "final_w_prior",
              "final_ret_q1", "final_ret_q4"]:
        L.append(f"- {c}: {med(e[c])}")
    L.append(f"- runs that gate: {int(e.t_gate.notna().sum())}/{len(e)}")
    for x, y in [("t_recent", "t_hazard"), ("t_recent", "t_prior"), ("t_prior", "t_hazard"), ("t_bayes", "t_hazard")]:
        L.append(f"- {x} − {y}: {lag(e[x], e[y])}")
(out / "RESULTS_auto.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))

# ------------------------------------------------------------------ figure
_style.apply(13)
fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True)
for j, arch in enumerate(a.arch):
    sub = df[df.arch == arch]
    if not len(sub):
        continue
    for seed, g in sub.groupby("seed"):
        g = g.sort_values("epoch")
        axes[0, j].plot(g.epoch, g.corr_bayes, color="#1f77b4", alpha=0.5, lw=1)
        axes[0, j].plot(g.epoch, g.corr_llr, color="#7f7f7f", alpha=0.5, lw=1)
        axes[1, j].plot(g.epoch, g.hazard_r2, color="#2ca02c", alpha=0.5, lw=1)
        axes[2, j].plot(g.epoch, g.w_recent, color="#d62728", alpha=0.5, lw=1)
        axes[2, j].plot(g.epoch, g.w_prior, color="#1f77b4", alpha=0.5, lw=1)
    axes[2, j].axhline(1, color="k", ls="--", lw=1)
    axes[2, j].axhline(0, color="k", lw=0.5)
    axes[2, j].set_ylim(-0.2, 1.5)
    axes[0, j].set_title(arch.upper(), fontsize=_style.fs(10))
    axes[2, j].set_xlabel("epoch")
axes[0, 0].set_ylabel("corr. with predictor")
axes[1, 0].set_ylabel("hazard decoding R²")
axes[2, 0].set_ylabel("weight / Bayes weight")
axes[0, 2].plot([], [], color="#1f77b4", label="Bayes predictive")
axes[0, 2].plot([], [], color="#7f7f7f", label="newest item's llr")
axes[0, 2].legend(fontsize=_style.fs(7.5), frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
axes[2, 2].plot([], [], color="#d62728", label="newest item, (1-2h)·llr")
axes[2, 2].plot([], [], color="#1f77b4", label="older items, (1-2h)·prior")
axes[2, 2].plot([], [], color="k", ls="--", lw=1, label="Bayes")
axes[2, 2].legend(fontsize=_style.fs(7.5), frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout()
fig.savefig(out / "nextev_learning.png", dpi=150, bbox_inches="tight")
FIGD = R / "figures"
FIGD.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIGD / f"fig10_selfsupervised_{a.objective}_{sigma_key(a.sigma)}.{ext}", dpi=200, bbox_inches="tight")
