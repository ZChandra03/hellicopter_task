#!/usr/bin/env python3
"""Mechanism over training: weight-change rank, gate paths, Jacobian outliers.

For every run (σ, objective, arch, seed) and checkpoints every 0.5 epoch up to
epoch 15, then every epoch, compute:

1. **Recurrent weight change.** ΔW(t) = W_hh(t) − W_hh(0), whole and per gate
   block. Singular values s1..s5, stable rank ‖ΔW‖²_F / s1², and the alignment
   of the top right singular vectors with the hazard and belief *encoding*
   directions (h-part of Cov(X, y) / Var y at evidence steps). The same for
   the increment since the previous analysed checkpoint, which is the
   accumulated (Adam-preconditioned) gradient over that interval.
   Encoding directions are those of this checkpoint (`*_now`) and of the final
   network (`*_fin`).
2. **Local retention r in b/a units.** For sampled (trial, item k) pairs, run
   the network over the real inputs from item k−1 to item k (4 null steps and
   the evidence step) and take r = [w_rep · J e_b] / [dz/dllr]. Here e_b is
   the belief encoding direction (state displacement per unit of Bayes
   log-odds) and dz/dllr is the response of the report logit to the last
   evidence item, in llr units (llr = 2e/σ²). This is the local, per-trial
   analogue of the regression ratio b/a (Bayes, σ = 1: about +0.38 in the
   lowest hazard quartile and −0.34 in the highest). Gated architectures are
   also run with gates held fixed (`gfix`: gate values kept, their dependence
   on the state removed) and with gates and candidate fixed (`direct`: only
   z⊙h for the GRU, f⊙c for the LSTM). The numerator changes per variant, the
   denominator is always the full network's.
3. **Jacobian spectrum of the item cycle** at 40 states: median over states of
   the 8 largest |λ| and of the 50th/90th percentile of |λ| (the bulk).

Writes results/mechanism/<sigma>/<arch>_<objective>_seed<k>.csv.

    python scripts/extract_mechanism.py --sigma 1 --objective joint --seeds 0 1 2
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.func import jacrev, jvp, vmap  # noqa: E402

import _path  # noqa: F401,E402
from helitask import statespace as ss  # noqa: E402
from helitask.data import load_split, sigma_key  # noqa: E402
from helitask.evaluation import EvalSet  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--objective", nargs="*", default=["joint"])
ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
ap.add_argument("--n-samples", type=int, default=800)
ap.add_argument("--n-jac", type=int, default=40)
ap.add_argument("--runs-root", default=None)
ap.add_argument("--force", action="store_true")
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
k_i = rng.integers(6, 20, a.n_samples)          # item k; cycle starts after item k-1
hz_s = HZ[tr_i, k_i - 1]                        # hazard estimate entering the cycle
q_lo, q_hi = np.quantile(hz_s, [0.25, 0.75])
root = Path(a.runs_root) if a.runs_root else Path(__file__).resolve().parents[1] / "results" / "runs"
root = root / sigma_key(a.sigma)
out_dir = Path(__file__).resolve().parents[1] / "results" / "mechanism" / sigma_key(a.sigma)
out_dir.mkdir(parents=True, exist_ok=True)
# inputs of each sampled cycle: steps idx[k-1]+1 .. idx[k]
X_cyc = torch.stack([es.x[t, idx[k - 1] + 1: idx[k] + 1] for t, k in zip(tr_i, k_i)])   # (M, 5, 2)
LLR_PER_E = 2.0 / a.sigma ** 2


def step_variant(model, x_t, s, mode):
    """One update; mode in full / gfix / direct (see module docstring)."""
    if mode == "full" or model.arch == "rnn":
        return model.step(x_t, s)
    W_ih, W_hh = model.rnn.weight_ih_l0, model.rnn.weight_hh_l0
    b_ih, b_hh = model.rnn.bias_ih_l0, model.rnn.bias_hh_l0
    n = model.n_rnn
    if model.arch == "gru":
        gi = x_t @ W_ih.T + b_ih
        gh = s @ W_hh.T + b_hh
        r = torch.sigmoid(gi[:, :n] + gh[:, :n]).detach()
        z = torch.sigmoid(gi[:, n:2 * n] + gh[:, n:2 * n]).detach()
        c = torch.tanh(gi[:, 2 * n:] + r * gh[:, 2 * n:])
        if mode == "direct":
            c = c.detach()
        return (1 - z) * c + z * s
    h, c = s[:, :n], s[:, n:]
    g = x_t @ W_ih.T + b_ih + h @ W_hh.T + b_hh
    i, f, gg, o = g.split(n, dim=-1)
    i, f, o = torch.sigmoid(i).detach(), torch.sigmoid(f).detach(), torch.sigmoid(o).detach()
    inp = i * torch.tanh(gg)
    if mode == "direct":
        inp = inp.detach()
    c_new = f * c + inp
    return torch.cat([o * torch.tanh(c_new), c_new], dim=-1)


def cycle_logit(model, s, xs, mode):
    """s: (D,), xs: (5, 2) -> report logit after the cycle."""
    s = s[None]
    for t in range(xs.shape[0]):
        s = step_variant(model, xs[t][None], s, mode)
    return model.rep_head(model.readout_h(s))[0, 0]


def cycle_state(model, s):
    """Zero-evidence cycle map (4 nulls, evidence 0), for the spectrum."""
    x0 = torch.zeros(1, 2, device=s.device)
    xe = torch.tensor([[0.0, 1.0]], device=s.device)
    s = s[None]
    for _ in range(4):
        s = model.step(x0, s)
    return model.step(xe, s)[0]


def enc_dir(X, y):
    yc = y - y.mean()
    return (X - X.mean(0)).T @ yc / (yc @ yc)


def svd_stats(M, dirs, prefix):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    o = {f"{prefix}_s{i + 1}": float(S[i]) for i in range(5)}
    fro2 = float((S ** 2).sum())
    o[f"{prefix}_fro"] = np.sqrt(fro2)
    o[f"{prefix}_srank"] = fro2 / max(S[0] ** 2, 1e-30)
    o[f"{prefix}_frac1"] = S[0] ** 2 / max(fro2, 1e-30)
    o[f"{prefix}_frac3"] = (S[:3] ** 2).sum() / max(fro2, 1e-30)
    for dn, d in dirs.items():
        d = d / np.linalg.norm(d)
        c = Vt[:5] @ d
        o[f"{prefix}_v1_cos2_{dn}"] = float(c[0] ** 2)
        o[f"{prefix}_v2_cos2_{dn}"] = float(c[1] ** 2)
        o[f"{prefix}_top3_cos2_{dn}"] = float((c[:3] ** 2).sum())
        if U.shape[0] == d.shape[0]:              # output side lives in hidden-unit space
            cl = U[:, :5].T @ d
            o[f"{prefix}_L1_cos2_{dn}"] = float(cl[0] ** 2)
            o[f"{prefix}_Ltop3_cos2_{dn}"] = float((cl[:3] ** 2).sum())
    return o


def block_names(arch):
    return {"rnn": ["all"], "gru": ["r", "z", "n"], "lstm": ["i", "f", "g", "o"]}[arch]


for arch in a.arch:
    for obj in a.objective:
        for seed in a.seeds:
            d = root / arch / obj / f"seed_{seed}"
            out = out_dir / f"{arch}_{obj}_seed{seed}.csv"
            if not (d / "done.json").exists() or (out.exists() and not a.force):
                continue
            t0 = time.time()
            cfg = json.loads((d / "config.json").read_text())
            n = cfg["n_rnn"]
            man = pd.read_csv(d / "manifest.csv")
            emax = int(man.epoch.max())
            want = list(np.arange(0, 15.01, 0.5)) + list(range(16, emax + 1))
            steps = sorted({int(man.step.iloc[(man.epoch - w).abs().idxmin()]) for w in want})
            model = TwoHeadRNN(arch, cfg["n_input"], n).to(dev)
            for p in model.parameters():
                p.requires_grad_(False)

            def load(st):
                model.load_state_dict(torch.load(d / f"ckpt/step_{st:06d}.pt", map_location=dev))

            def enc_dirs():
                S = ss.full_states(model, es)
                X = S[:, idx[5:]].reshape(-1, S.shape[-1]).astype(np.float64)
                eb = enc_dir(X, L[:, 5:].reshape(-1))
                eh = enc_dir(X, HZ[:, 5:].reshape(-1))
                return S, eb, eh

            load(steps[-1])
            _, eb_fin, eh_fin = enc_dirs()
            load(0)
            W0 = model.rnn.weight_hh_l0.detach().cpu().double().numpy()
            W_prev = W0
            rows = []
            for st in steps:
                load(st)
                W = model.rnn.weight_hh_l0.detach().cpu().double().numpy()
                S, eb, eh = enc_dirs()
                row = {"arch": arch, "objective": obj, "seed": seed, "step": st,
                       "epoch": st / cfg["steps_per_epoch"]}
                dirs = {"haz_now": eh[:n], "bel_now": eb[:n], "haz_fin": eh_fin[:n], "bel_fin": eb_fin[:n]}
                dW, inc = W - W0, W - W_prev
                if st > 0:
                    row.update(svd_stats(dW, dirs, "dW"))
                    row.update(svd_stats(inc, dirs, "inc"))
                    for bi, bn in enumerate(block_names(arch)):
                        row.update(svd_stats(dW[bi * n:(bi + 1) * n], dirs, f"dW_{bn}"))
                W_prev = W
                # ---- local retention
                s0 = torch.tensor(S[tr_i, idx[k_i - 1]], device=dev, dtype=torch.float32)
                vb = torch.tensor(eb, device=dev, dtype=torch.float32).expand_as(s0)
                one = torch.zeros_like(X_cyc)
                one[:, -1, 0] = 1.0
                _, dz_de = vmap(lambda s, xs, v: jvp(lambda xx: cycle_logit(model, s, xx, "full"), (xs,), (v,)))(
                    s0, X_cyc, one)
                dz_dllr = (dz_de / LLR_PER_E).cpu().numpy()
                row["dz_dllr_med"] = float(np.median(dz_dllr))
                modes = ["full"] if arch == "rnn" else ["full", "gfix", "direct"]
                for mode in modes:
                    _, num = vmap(lambda s, xs, v: jvp(lambda ss_: cycle_logit(model, ss_, xs, mode), (s,), (v,)))(
                        s0, X_cyc, vb)
                    num = num.cpu().numpy()
                    ok = np.abs(dz_dllr) > 1e-3
                    r = np.where(ok, num / np.where(ok, dz_dllr, 1), np.nan)
                    row[f"r_{mode}_q1"] = float(np.nanmean(r[hz_s <= q_lo]))
                    row[f"r_{mode}_q4"] = float(np.nanmean(r[hz_s >= q_hi]))
                    row[f"r_{mode}_mean"] = float(np.nanmean(r))
                    row[f"r_{mode}_corr_hz"] = float(pd.Series(r).corr(pd.Series(hz_s)))
                    row[f"num_{mode}_q1"] = float(np.mean(num[hz_s <= q_lo]))
                    row[f"num_{mode}_q4"] = float(np.mean(num[hz_s >= q_hi]))
                # ---- spectrum
                J = vmap(jacrev(lambda s: cycle_state(model, s)))(s0[: a.n_jac]).double()
                ev = torch.linalg.eigvals(J).abs().cpu().numpy()
                ev = -np.sort(-ev, axis=1)
                for i in range(8):
                    row[f"lam{i + 1}"] = float(np.median(ev[:, i]))
                row["bulk_q50"] = float(np.median(np.quantile(ev, 0.5, axis=1)))
                q90 = np.quantile(ev, 0.9, axis=1)
                row["bulk_q90"] = float(np.median(q90))
                row["n_out"] = float(np.median((ev > 2 * q90[:, None]).sum(1)))
                row["n_above_0p5"] = float(np.median((ev > 0.5).sum(1)))
                rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"{arch}/{obj}/seed_{seed}: {len(rows)} ckpts in {time.time() - t0:.0f}s", flush=True)
