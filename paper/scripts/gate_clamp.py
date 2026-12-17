#!/usr/bin/env python3
"""Which gate carries the hazard dependence? Clamp one gate to its mean.

Final networks (σ given, joint objective). For each gate of the GRU (r, z) and
LSTM (i, f, o), replace the gate's value at every step by its per-unit mean
over the sampled item cycles. This removes the gate's dependence on the state
(and so on hazard) but keeps its average level. Then measure the local
retention r = [w_rep · J e_b] / [dz/dllr] of the clamped network, in hazard
quartiles (as in extract_mechanism.py; the denominator is the clamped
network's own evidence sensitivity). Also reports how well the gate vector
encodes Bayes hazard and belief (cross-validated ridge R², from the gate
values at the evidence step).

Writes results/mechanism/<sigma>/gate_clamp.csv and gate_clamp.md.

    python scripts/gate_clamp.py --sigma 1
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.func import jvp, vmap  # noqa: E402

import _path  # noqa: F401,E402
from helitask import statespace as ss  # noqa: E402
from helitask.data import load_split, sigma_key  # noqa: E402
from helitask.evaluation import EvalSet  # noqa: E402
from helitask.features import cv_ridge_r2  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--objective", default="joint")
ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
ap.add_argument("--n-samples", type=int, default=800)
a = ap.parse_args()
torch.set_num_threads(1)
dev = torch.device("cuda")
es = EvalSet(load_split(a.sigma, "val"), dev)
B = es.bayes
idx = es.ev_idx
L = np.clip(B["log_odds"], -8, 8)
HZ = B["hazard_mean"]
rng = np.random.default_rng(0)
tr_i = rng.choice(len(es.x), a.n_samples)
k_i = rng.integers(6, 20, a.n_samples)
hz_s = HZ[tr_i, k_i - 1]
q_lo, q_hi = np.quantile(hz_s, [0.25, 0.75])
X_cyc = torch.stack([es.x[t, idx[k - 1] + 1: idx[k] + 1] for t, k in zip(tr_i, k_i)])
LLR_PER_E = 2.0 / a.sigma ** 2
root = Path(__file__).resolve().parents[1] / "results"
out_dir = root / "mechanism" / sigma_key(a.sigma)
out_dir.mkdir(parents=True, exist_ok=True)
GATES = {"gru": ["r", "z"], "lstm": ["i", "f", "o"]}


def step(model, x_t, s, clamp=None, means=None, record=None):
    W_ih, W_hh = model.rnn.weight_ih_l0, model.rnn.weight_hh_l0
    b_ih, b_hh = model.rnn.bias_ih_l0, model.rnn.bias_hh_l0
    n = model.n_rnn
    if model.arch == "gru":
        gi = x_t @ W_ih.T + b_ih
        gh = s @ W_hh.T + b_hh
        g = {"r": torch.sigmoid(gi[:, :n] + gh[:, :n]), "z": torch.sigmoid(gi[:, n:2 * n] + gh[:, n:2 * n])}
        if clamp:
            g[clamp] = means[clamp].expand_as(g[clamp])
        if record is not None:
            record.append(g)
        c = torch.tanh(gi[:, 2 * n:] + g["r"] * gh[:, 2 * n:])
        return (1 - g["z"]) * c + g["z"] * s
    h, c = s[:, :n], s[:, n:]
    pre = x_t @ W_ih.T + b_ih + h @ W_hh.T + b_hh
    i, f, gg, o = pre.split(n, dim=-1)
    g = {"i": torch.sigmoid(i), "f": torch.sigmoid(f), "o": torch.sigmoid(o)}
    if clamp:
        g[clamp] = means[clamp].expand_as(g[clamp])
    if record is not None:
        record.append(g)
    c_new = g["f"] * c + g["i"] * torch.tanh(gg)
    return torch.cat([g["o"] * torch.tanh(c_new), c_new], dim=-1)


def cyc(model, s, xs, clamp, means):
    s = s[None]
    for t in range(xs.shape[0]):
        s = step(model, xs[t][None], s, clamp, means)
    return model.rep_head(model.readout_h(s))[0, 0]


def enc_dir(X, y):
    yc = y - y.mean()
    return (X - X.mean(0)).T @ yc / (yc @ yc)


rows = []
for arch in ["gru", "lstm"]:
    for seed in a.seeds:
        d = root / "runs" / sigma_key(a.sigma) / arch / a.objective / f"seed_{seed}"
        if not (d / "done.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        man = pd.read_csv(d / "manifest.csv")
        model = TwoHeadRNN(arch, cfg["n_input"], cfg["n_rnn"]).to(dev)
        model.load_state_dict(torch.load(d / f"ckpt/step_{int(man.step.max()):06d}.pt", map_location=dev))
        for p in model.parameters():
            p.requires_grad_(False)
        S = ss.full_states(model, es)
        X = S[:, idx[5:]].reshape(-1, S.shape[-1]).astype(np.float64)
        eb = enc_dir(X, L[:, 5:].reshape(-1))
        s0 = torch.tensor(S[tr_i, idx[k_i - 1]], device=dev, dtype=torch.float32)
        # gate means over the sampled cycles, and gate values at the evidence step
        rec = []
        with torch.no_grad():
            s = s0
            for t in range(X_cyc.shape[1]):
                s = step(model, X_cyc[:, t], s, record=rec)
        means = {gn: torch.stack([r[gn] for r in rec]).mean((0, 1)) for gn in GATES[arch]}
        vb = torch.tensor(eb, device=dev, dtype=torch.float32).expand_as(s0)
        one = torch.zeros_like(X_cyc)
        one[:, -1, 0] = 1.0
        for clamp in [None] + GATES[arch]:
            _, dz = vmap(lambda s, xs, v: jvp(lambda xx: cyc(model, s, xx, clamp, means), (xs,), (v,)))(s0, X_cyc, one)
            _, num = vmap(lambda s, xs, v: jvp(lambda q: cyc(model, q, xs, clamp, means), (s,), (v,)))(s0, X_cyc, vb)
            dz, num = (dz / LLR_PER_E).cpu().numpy(), num.cpu().numpy()
            ok = np.abs(dz) > 1e-3
            r = np.where(ok, num / np.where(ok, dz, 1), np.nan)
            row = {"arch": arch, "seed": seed, "clamp": clamp or "none",
                   "r_q1": float(np.nanmean(r[hz_s <= q_lo])), "r_q4": float(np.nanmean(r[hz_s >= q_hi])),
                   "dz_dllr_med": float(np.median(dz))}
            if clamp:
                G = rec[-1][clamp].cpu().numpy().astype(np.float64)      # gate at the evidence step
                row["gate_r2_hazard"] = cv_ridge_r2(G, hz_s, tr_i % 5)
                row["gate_r2_belief"] = cv_ridge_r2(G, L[tr_i, k_i - 1], tr_i % 5)
                row["gate_sd"] = float(G.std(0).mean())
            rows.append(row)
        print(arch, seed, flush=True)
df = pd.DataFrame(rows)
df.to_csv(out_dir / ("gate_clamp.csv" if a.objective == "joint" else f"gate_clamp_{a.objective}.csv"), index=False)
L_ = [f"# Gate clamp, {sigma_key(a.sigma)}, {a.objective} final networks (gate_clamp.py)\n",
      "Median [IQR] over seeds. r_q1 / r_q4: local retention in the lowest / highest hazard quartile.\n",
      "| arch | clamped gate | r_q1 | r_q4 | q1 − q4 | gate R² hazard | gate R² belief |", "|---|---|---|---|---|---|---|"]


def m(x):
    x = np.asarray(x, float)
    return f"{np.nanmedian(x):.2f} [{np.nanpercentile(x, 25):.2f}, {np.nanpercentile(x, 75):.2f}]"


for (arch, clamp), g in df.groupby(["arch", "clamp"], sort=False):
    L_.append(f"| {arch} | {clamp} | {m(g.r_q1)} | {m(g.r_q4)} | {m(g.r_q1 - g.r_q4)} | "
              f"{m(g.gate_r2_hazard) if 'gate_r2_hazard' in g and g.gate_r2_hazard.notna().any() else '—'} | "
              f"{m(g.gate_r2_belief) if 'gate_r2_belief' in g and g.gate_r2_belief.notna().any() else '—'} |")
(out_dir / ("gate_clamp.md" if a.objective == "joint" else f"gate_clamp_{a.objective}.md")).write_text("\n".join(L_) + "\n", encoding="utf-8")
print("\n".join(L_))
