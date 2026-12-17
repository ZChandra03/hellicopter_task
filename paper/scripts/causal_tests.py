#!/usr/bin/env python3
"""Causal tests of the hazard axis in trained (stage-2) networks.

For each run (final checkpoint by default):
  1. Fit ridge decoders on 2,000 training trials (all timesteps) for Bayes
     hazard mean, hazard mean^2, hazard sd (-> 3-dim hazard subspace) and for
     belief (clipped log-odds, |log-odds|, P(+)-0.5 -> 3-dim belief subspace).
  2. Roll out the validation trials step by step with:
       none            no intervention (checks the rollout)
       clamp_hazard    hazard *encoding* subspace (regression of state on
                       hm, hm^2, hsd) clamped to its per-timestep mean
       clamp_belief    belief encoding subspace clamped (specificity control)
       clamp_hazard_decoder  the 3 ridge-decoder directions clamped instead
       clamp_random    3 random orthonormal directions in the top-10 PC span
                       (3 draws)
       clamp_rorth     the same, but orthogonal to the hazard and belief
                       subspaces (specificity control; 3 draws)
       set_h=<v>       decoded hazard overwritten with v at every step, moving
                       along the hazard-mean encoding axis
  3. Record accuracy, conflict accuracy, agreement with Bayes / last evidence,
     hazard accuracy and retention by hazard quartile.

Writes results/causal/sigma_k/causal_<stage>.csv.

    python scripts/causal_tests.py --sigma 1 --stage final
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import _path  # noqa: F401,E402
from helitask import causal as C  # noqa: E402
from helitask.data import load_split, sigma_key  # noqa: E402
from helitask.evaluation import EvalSet  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402
from helitask.statespace import pca_fit  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--objective", default="joint")
ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
ap.add_argument("--stage", choices=["final", "heuristic"], default="final")
ap.add_argument("--h-values", nargs="*", type=float, default=[0.2, 0.35, 0.5, 0.65, 0.8])
a = ap.parse_args()
dev = torch.device("cuda")
sk = sigma_key(a.sigma)
es = EvalSet(load_split(a.sigma, "val"), dev)
tr = load_split(a.sigma, "train")
rng = np.random.default_rng(0)
tr = tr.subset(np.sort(rng.choice(len(tr.evidence), 2000, replace=False)))
es_tr = EvalSet(tr, dev)
bt = es_tr.bayes
T = es.x.shape[1]
targets = {
    "hm": C.per_step_targets(bt["hazard_mean"], T), "hsd": C.per_step_targets(bt["hazard_sd"], T),
    "L": C.per_step_targets(np.clip(bt["log_odds"], -8, 8), T), "p": C.per_step_targets(bt["p_plus"] - 0.5, T)}
tt = pd.read_csv(PAPER / "results" / "transitions" / sk / "transition_times.csv")
out_dir = PAPER / "results" / "causal" / sk
out_dir.mkdir(parents=True, exist_ok=True)
out_csv = out_dir / f"causal_{a.stage}_{a.objective}.csv"
done = set()
if out_csv.exists():
    d0 = pd.read_csv(out_csv)
    done = set(zip(d0.arch, d0.seed))
for arch in a.arch:
    for seed in a.seeds:
        if (arch, seed) in done:
            continue
        d = PAPER / "results" / "runs" / sk / arch / a.objective / f"seed_{seed}"
        cfg = json.loads((d / "config.json").read_text())
        man = pd.read_csv(d / "manifest.csv")
        if a.stage == "final":
            ep = man.epoch.max()
        else:
            q = tt.query("arch==@arch and objective==@a.objective and seed==@seed and metric=='acc_predict'")
            ep = max(1.0, q.t20.iloc[0] - 1) if len(q) and np.isfinite(q.t20.iloc[0]) else 3.0
        i = (man.epoch - ep).abs().idxmin()
        model = TwoHeadRNN(arch, cfg["n_input"], cfg["n_rnn"]).to(dev).eval()
        model.load_state_dict(torch.load(d / man.file[i], map_location=dev))
        t0 = time.time()
        S = C.states_all(model, es_tr.x).cpu().numpy()            # (N, T, D)
        m_t = S.mean(0)                                           # per-timestep mean
        X = S.reshape(-1, S.shape[-1]).astype(np.float64)
        sub = np.random.default_rng(1).choice(len(X), min(len(X), 60000), replace=False)
        Xs = X[sub]
        fit = {k: C.ridge(Xs, v.reshape(-1)[sub]) for k, v in targets.items()}
        fit["hm2"] = C.ridge(Xs, (targets["hm"] ** 2).reshape(-1)[sub])
        fit["absL"] = C.ridge(Xs, np.abs(targets["L"]).reshape(-1)[sub])
        Yh = np.column_stack([targets["hm"].reshape(-1)[sub], (targets["hm"] ** 2).reshape(-1)[sub],
                              targets["hsd"].reshape(-1)[sub]])
        Yb = np.column_stack([targets["L"].reshape(-1)[sub], np.abs(targets["L"]).reshape(-1)[sub],
                              targets["p"].reshape(-1)[sub]])
        E_h = C.encoding_axes(Xs, Yh)
        E_b = C.encoding_axes(Xs, Yb)
        P_h = C.orthonormal(*E_h.T)
        P_b = C.orthonormal(*E_b.T)
        P_hd = C.orthonormal(fit["hm"][0], fit["hm2"][0], fit["hsd"][0])
        e_hm = C.encoding_axes(Xs, targets["hm"].reshape(-1)[sub][:, None])[:, 0]   # univariate hazard axis
        _, _, V = pca_fit(S)
        conds = {"none": None, "clamp_hazard": C.make_clamp(P_h, m_t, dev),
                 "clamp_belief": C.make_clamp(P_b, m_t, dev),
                 "clamp_hazard_decoder": C.make_clamp(P_hd, m_t, dev)}
        for r in range(3):
            R = V[:, :10] @ np.linalg.qr(np.random.default_rng(10 + r).normal(size=(10, 3)))[0]
            conds[f"clamp_random{r}"] = C.make_clamp(R, m_t, dev)
            # random directions in the top-10 PC span, orthogonal to the hazard and belief subspaces
            B = np.column_stack([P_h, P_b])
            Q = V[:, :10] - B @ np.linalg.lstsq(B, V[:, :10], rcond=None)[0]
            Q, _ = np.linalg.qr(Q)
            Rr = Q @ np.linalg.qr(np.random.default_rng(20 + r).normal(size=(Q.shape[1], 3)))[0]
            conds[f"clamp_rorth{r}"] = C.make_clamp(Rr, m_t, dev)
        w, b0, mu, _ = fit["hm"]
        for h in a.h_values:
            conds[f"set_h={h}"] = C.make_set_hazard(w, b0, mu, h, dev, direction=e_hm)
        rows = []
        for name, f in conds.items():
            z, zh = C.rollout(model, es.x, f)
            rows.append({"arch": arch, "objective": a.objective, "seed": seed, "stage": a.stage,
                         "epoch": float(man.epoch[i]), "condition": name,
                         "r2_hm": fit["hm"][3], "r2_L": fit["L"][3], **C.behaviour(z, zh, es)})
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        print(f"{arch} seed {seed} ep {man.epoch[i]:.1f}: {time.time() - t0:.0f}s", flush=True)
        print(df[["condition", "acc_report", "acc_conflict", "agree_bayes", "acc_predict",
                  "net_retain_rel_q1", "net_retain_rel_q4", "retain_all"]].round(3).to_string(index=False), flush=True)
