#!/usr/bin/env python3
"""What strategy does the hazard-only GRU use on its ~62% plateau?

The hazard-only GRU (sigma = 1) has a two-step accuracy curve: about 0.62 from
epoch ~2.5 to ~6, then about 0.82. For a plateau checkpoint (epoch 4) and the
final checkpoint we compare the hazard-head logit with candidate summaries of
the evidence:

  bayes_hmean     Bayesian E[h | e_1..e_K]
  flips_all       number of sign changes among e_1..e_K
  flips_last_w    sign changes among the last w items
  neg_prod        -sum_k e_k e_{k-1}  (soft switch count)
  abs_diff        sum_k |e_k - e_{k-1}|
  abs_sum         -|sum_k e_k|  (low when evidence is consistent: a by-product of integration)
  abs_leak_l      -|leaky sum of e with leak l|
  mean_abs        mean |e_k|   (evidence magnitude; uninformative about h)

For each: Spearman correlation with the network logit, and the accuracy of the
feature itself (best threshold) on the true label 1[h >= 0.5]. Also a ridge
fit of the logit on per-position features (sign-flip indicators, products
e_k e_{k-1}, |e_k|) to get a temporal kernel.

Symmetry test: the task is symmetric under e -> -e (hazard is unchanged), so a
correct hazard readout satisfies z(e) = z(-e). We split the logit into a
symmetric part zs = (z(e) + z(-e))/2 and an antisymmetric part
za = (z(e) - z(-e))/2 and report the variance share of za, the accuracy of zs
alone, and how each part relates to the switch count and the signed sum.

Writes results/hazard_plateau/{features_corr,kernels}.csv and a figure.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import _path  # noqa: F401,E402
from helitask.data import encode_inputs, load_split  # noqa: E402
from helitask.evaluation import EvalSet  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "results" / "hazard_plateau"
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
SIGMA = 1.0
es = EvalSet(load_split(SIGMA, "val"), dev)
E = np.asarray(es.split.evidence, dtype=np.float64)          # (N, K)
N, K = E.shape
y = (np.asarray(es.split.true_predict) > 0).astype(int)
b = es.bayes
x_neg = encode_inputs(-E.astype(np.float32)).to(dev)            # same trials, evidence sign-flipped
ssum = E.sum(1)
sg = np.sign(E)
flip = (sg[:, 1:] != sg[:, :-1]).astype(float)                 # (N, K-1)
prod = E[:, 1:] * E[:, :-1]


def leaky(e, lam):
    s = np.zeros(len(e))
    for k in range(e.shape[1]):
        s = (1 - lam) * s + e[:, k]
    return s


feats = {"bayes_hmean": b["hazard_mean"][:, -1], "flips_all": flip.sum(1),
         "neg_prod": -prod.sum(1), "abs_diff": np.abs(np.diff(E, axis=1)).sum(1),
         "abs_sum": -np.abs(E.sum(1)), "mean_abs": np.abs(E).mean(1)}
for w in (3, 5, 8, 12):
    feats[f"flips_last_{w}"] = flip[:, -w:].sum(1)
for lam in (0.1, 0.3):
    feats[f"abs_leak_{lam}"] = -np.abs(leaky(E, lam))


def best_acc(f, y):
    o = np.argsort(f)
    fs, ys = f[o], y[o]
    # predict 1 when f > threshold; try every cut
    c1 = np.concatenate([[0], np.cumsum(ys)])                  # positives at or below cut
    n = len(y)
    acc = ((np.arange(n + 1) - c1) + (ys.sum() - c1)) / n       # negatives below + positives above
    cuts = np.concatenate([[True], fs[1:] != fs[:-1], [True]])  # only between distinct values
    return float(acc[cuts].max())


feat_acc = {k: best_acc(v, y) for k, v in feats.items()}
X_pos = np.column_stack([flip, prod, np.abs(E)])
names_pos = [f"flip_{k + 2}" for k in range(K - 1)] + [f"prod_{k + 2}" for k in range(K - 1)] + \
            [f"abs_{k + 1}" for k in range(K)]


def ridge_cv(X, z, lam=1.0, folds=5):
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(z))
    pred = np.empty(len(z))
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        A = np.column_stack([Xs[tr], np.ones(len(tr))])
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ z[tr])
        pred[te] = np.column_stack([Xs[te], np.ones(len(te))]) @ w
    A = np.column_stack([Xs, np.ones(len(z))])
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ z)
    r2 = 1 - np.sum((z - pred) ** 2) / np.sum((z - z.mean()) ** 2)
    return float(r2), w[:-1]


rows, krows = [], []
for seed in range(10):
    d = PAPER / "results" / "runs" / "sigma_1" / "gru" / "hazard" / f"seed_{seed}"
    cfg = json.loads((d / "config.json").read_text())
    man = pd.read_csv(d / "manifest.csv")
    for stage, ep in (("plateau", 4.0), ("final", man.epoch.max())):
        i = (man.epoch - ep).abs().idxmin()
        model = TwoHeadRNN("gru", cfg["n_input"], cfg["n_rnn"]).to(dev).eval()
        model.load_state_dict(torch.load(d / man.file[i], map_location=dev))
        with torch.no_grad():
            z = torch.cat([model(es.x[j:j + 500])[1] for j in range(0, N, 500)])
            zn = torch.cat([model(x_neg[j:j + 500])[1] for j in range(0, N, 500)])
        z, zn = z.double().cpu().numpy(), zn.double().cpu().numpy()
        zs, za = (z + zn) / 2, (z - zn) / 2
        acc = float(((z > 0).astype(int) == y).mean())
        row = {"seed": seed, "stage": stage, "epoch": float(man.epoch[i]), "acc": acc,
               "sym_corr": float(np.corrcoef(z, zn)[0, 1]),
               "antisym_var_share": float(za.var() / (za.var() + zs.var())),
               "acc_sym_part": float(((zs > np.median(zs)) == y).mean()) if stage == "plateau" else float(((zs > 0) == y).mean()),
               "rho_sym_flips": float(spearmanr(zs, feats["flips_all"])[0]),
               "rho_sym_bayes": float(spearmanr(zs, feats["bayes_hmean"])[0]),
               "rho_antisym_sum": float(spearmanr(za, ssum)[0]),
               "acc_when_sum_pos": float(((z[ssum > 0] > 0) == y[ssum > 0]).mean()),
               "acc_when_sum_neg": float(((z[ssum < 0] > 0) == y[ssum < 0]).mean())}
        for k, v in feats.items():
            row[f"rho_{k}"] = float(spearmanr(z, v)[0])
            # how often the network agrees with the feature's own best-threshold decision
        r2, w = ridge_cv(X_pos, z)
        row["kernel_r2"] = r2
        for sub, cols in (("flip", slice(0, K - 1)), ("prod", slice(K - 1, 2 * K - 2)), ("abs", slice(2 * K - 2, None))):
            r2s, _ = ridge_cv(X_pos[:, cols], z)
            row[f"kernel_r2_{sub}"] = r2s
        rows.append(row)
        krows += [{"seed": seed, "stage": stage, "feature": n, "w": float(x)} for n, x in zip(names_pos, w)]
        print(seed, stage, round(acc, 3), round(r2, 3), flush=True)

R = pd.DataFrame(rows)
R.to_csv(OUT / "features_corr.csv", index=False)
KR = pd.DataFrame(krows)
KR.to_csv(OUT / "kernels.csv", index=False)
pd.DataFrame({"feature": list(feat_acc), "own_accuracy": list(feat_acc.values())}).to_csv(
    OUT / "feature_accuracy.csv", index=False)
pd.set_option("display.width", 250)
print("feature accuracy:", {k: round(v, 3) for k, v in feat_acc.items()})
print(R.groupby("stage").median(numeric_only=True).T.round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, sub in zip(axes, ("flip", "prod", "abs")):
    for stage, col in (("plateau", "#e08a00"), ("final", "#2a7de1")):
        g = KR[(KR.stage == stage) & KR.feature.str.startswith(sub + "_")].copy()
        g["k"] = g.feature.str.split("_").str[1].astype(int)
        m = g.groupby("k").w.median()
        ax.plot(m.index, m.values, "o-", color=col, label=stage, ms=3)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title({"flip": "sign flip at item k", "prod": "product e_k e_(k-1)", "abs": "|e_k|"}[sub], loc="left")
    ax.set_xlabel("item k")
axes[0].set_ylabel("ridge weight (standardised)")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "kernels.png", dpi=150)

# trajectory: accuracy and antisymmetric share across training (epochs 0-14)
traj = []
for seed in range(10):
    d = PAPER / "results" / "runs" / "sigma_1" / "gru" / "hazard" / f"seed_{seed}"
    cfg = json.loads((d / "config.json").read_text())
    man = pd.read_csv(d / "manifest.csv")
    model = TwoHeadRNN("gru", cfg["n_input"], cfg["n_rnn"]).to(dev).eval()
    for ep in np.arange(0.5, 14.01, 0.5):
        i = (man.epoch - ep).abs().idxmin()
        model.load_state_dict(torch.load(d / man.file[i], map_location=dev))
        with torch.no_grad():
            z = torch.cat([model(es.x[j:j + 500])[1] for j in range(0, N, 500)]).double().cpu().numpy()
            zn = torch.cat([model(x_neg[j:j + 500])[1] for j in range(0, N, 500)]).double().cpu().numpy()
        zs, za = (z + zn) / 2, (z - zn) / 2
        traj.append({"seed": seed, "epoch": float(man.epoch[i]), "acc": float(((z > 0) == y).mean()),
                     "antisym_var_share": float(za.var() / (za.var() + zs.var() + 1e-12)),
                     "rho_sym_flips": float(spearmanr(zs, feats["flips_all"])[0])})
TJ = pd.DataFrame(traj)
TJ.to_csv(OUT / "trajectory.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for seed, g in TJ.groupby("seed"):
    ax[0].plot(g.epoch, g.acc, color="#2a7de1", lw=0.8, alpha=0.7)
    ax[1].plot(g.epoch, g.antisym_var_share, color="#c0392b", lw=0.8, alpha=0.7)
ax[0].set_title("A  hazard accuracy", loc="left")
ax[1].set_title("B  sign-antisymmetric share of logit variance", loc="left")
for a in ax:
    a.set_xlabel("training epoch")
fig.tight_layout()
fig.savefig(OUT / "trajectory.png", dpi=150)
# per seed: epoch at which accuracy first exceeds 0.72 vs antisym share first below 0.2
ev = []
for seed, g in TJ.groupby("seed"):
    g = g.sort_values("epoch")
    ta = g.epoch[g.acc > 0.72].min()
    ts = g.epoch[(g.antisym_var_share < 0.2) & (g.epoch > 1.5)].min()
    ev.append({"seed": seed, "t_acc_0.72": ta, "t_antisym_below_0.2": ts})
EV = pd.DataFrame(ev)
EV.to_csv(OUT / "trajectory_events.csv", index=False)
print(EV.to_string(index=False))
