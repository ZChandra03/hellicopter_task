#!/usr/bin/env python3
"""State-patching (interchange) test of hazard gating; needs no linear axis.

For every validation trial A, the network state just before the last item
(after the four null steps that follow item K-1) is replaced by the state of a
donor trial B at the same timestep. B is chosen to have nearly the same Bayes
belief L_{K-1} (|dL| < tol) but a hazard estimate from a chosen quartile.
Trial A's last item is then presented and the final report logit z' recorded.

Retention of the (recipient's) previous belief, z' ~ a*llr_K + b*L_{K-1}, is
computed for donors from the lowest vs the highest hazard quartile, and for
self-patching (B = A). If the state carries a hazard gate, retention follows
the donor's hazard; for a hazard-blind network it does not change.

Writes results/causal/sigma_k/patch_<stage>_<objective>.csv.

    python scripts/causal_patch.py --sigma 1 --stage final
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import _path  # noqa: F401,E402
from helitask import causal as C  # noqa: E402
from helitask.data import load_split, sigma_key  # noqa: E402
from helitask.evaluation import EvalSet  # noqa: E402
from helitask.models import TwoHeadRNN  # noqa: E402
from helitask.statespace import _retention_by_bin  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--arch", nargs="*", default=["gru", "lstm", "rnn"])
ap.add_argument("--objective", default="joint")
ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
ap.add_argument("--stage", choices=["final", "heuristic"], default="final")
ap.add_argument("--tol", type=float, default=0.25)
ap.add_argument("--bayes-only", action="store_true",
                help="recompute only the Bayes reference rows of an existing CSV")
a = ap.parse_args()
dev = torch.device("cuda")
sk = sigma_key(a.sigma)
es = EvalSet(load_split(a.sigma, "val"), dev)
b = es.bayes
Lprev = np.clip(b["log_odds"][:, -2], -8, 8)
hz = b["hazard_mean"][:, -2]
llr = b["llr"][:, -1]
edges = np.quantile(hz, [0.25, 0.75])
low, high = np.where(hz <= edges[0])[0], np.where(hz >= edges[1])[0]
rng = np.random.default_rng(0)


def pick(pool):
    """For each recipient, a donor from `pool` with |L_B - L_A| < tol (nearest if none)."""
    Lp = Lprev[pool]
    order = np.argsort(Lp)
    Ls = Lp[order]
    out = np.empty(len(Lprev), dtype=int)
    for i, L in enumerate(Lprev):
        lo, hi = np.searchsorted(Ls, L - a.tol), np.searchsorted(Ls, L + a.tol)
        if hi > lo:
            out[i] = pool[order[rng.integers(lo, hi)]]
        else:
            out[i] = pool[order[min(np.searchsorted(Ls, L), len(Ls) - 1)]]
    return out


donors = {"self": np.arange(len(Lprev)), "low_hazard_donor": pick(low), "high_hazard_donor": pick(high)}
match_err = {k: float(np.median(np.abs(Lprev[v] - Lprev))) for k, v in donors.items()}
tt = pd.read_csv(PAPER / "results" / "transitions" / sk / "transition_times.csv")
T = es.x.shape[1]
out_csv = PAPER / "results" / "causal" / sk / f"patch_{a.stage}_{a.objective}.csv"
out_csv.parent.mkdir(parents=True, exist_ok=True)
rows = []
for arch in ([] if a.bayes_only else a.arch):
    for seed in a.seeds:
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
        with torch.no_grad():
            S = C.states_all(model, es.x)                 # (N, T, D)
            s_pre = S[:, T - 2]                           # state just before the last item
            x_last = es.x[:, T - 1]
            for name, idx in donors.items():
                s = model.step(x_last, s_pre[torch.as_tensor(idx, device=dev)])
                z = model.rep_head(model.readout_h(s)).squeeze(-1).double().cpu().numpy()
                r = _retention_by_bin(z, Lprev, llr, hz, 1, "x")["x_retain_rel_q1"]
                rows.append({"arch": arch, "objective": a.objective, "seed": seed, "stage": a.stage,
                             "epoch": float(man.epoch[i]), "condition": name, "retain": r,
                             "acc_report": float((np.where(z >= 0, 1, -1) == es.split.true_report).mean()),
                             "median_abs_dL": match_err[name]})
        print(arch, seed, [round(r["retain"], 3) for r in rows[-3:]], flush=True)
# reference: Bayes observer patched the same way. Its "state" before the last item
# is the joint posterior over (state, hazard); swapping it for the donor's gives the
# donor's predictive log-odds for s_K (prior_log_odds, which keeps the state-hazard
# correlation of the joint posterior), combined with the recipient's last sample.
# (An earlier version combined the recipient's belief with the donor's E[h] as a
# plug-in hazard; that ignores the correlation and understates Bayesian gating at
# high noise.)
for name, idx in donors.items():
    z = b["prior_log_odds"][idx, -1] + llr
    r = _retention_by_bin(z, Lprev, llr, hz, 1, "x")["x_retain_rel_q1"]
    rows.append({"arch": "bayes", "objective": a.objective, "seed": -1, "stage": a.stage, "epoch": np.nan,
                 "condition": name, "retain": r, "acc_report": float((np.sign(z) == es.split.true_report).mean()),
                 "median_abs_dL": match_err[name]})
if a.bayes_only:
    old = pd.read_csv(out_csv)
    rows = old[old.arch != "bayes"].to_dict("records") + rows
pd.DataFrame(rows).to_csv(out_csv, index=False)
D = pd.DataFrame(rows)
print(D.groupby(["arch", "condition"]).retain.median().unstack().round(3))
print(D.groupby(["arch", "condition"]).retain.agg(["min", "max"]).round(3))
