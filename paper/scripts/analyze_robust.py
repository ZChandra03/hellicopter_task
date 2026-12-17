#!/usr/bin/env python3
"""Learning-rate / width robustness (sigma = 1, joint, 3 seeds per variant).

Same event definitions as analyze_stage_order.py. The base setting
(lr 3e-4, 128 units) uses seeds 0-2 of the main sweep. Epochs are also
expressed in optimiser steps x lr ("lr-scaled epochs", relative to 3e-4)
so that learning-rate variants can be compared on one axis.

Writes results/robust/{robust_runs, robust_summary}.csv.

    python scripts/analyze_robust.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
R = PAPER / "results"
VAR = {"base": (R / "runs", 3e-4, 128), "lr1e-3": (R / "runs_robust" / "lr1e-3", 1e-3, 128),
       "lr1e-4": (R / "runs_robust" / "lr1e-4", 1e-4, 128), "w64": (R / "runs_robust" / "w64", 3e-4, 64),
       "w256": (R / "runs_robust" / "w256", 3e-4, 256)}


def first_gate(ep, q1, q4):
    """q4 < -0.2 while q1 > 0.05 (hazard-dependent sign), 2 consecutive checkpoints."""
    ok = (q4 < -0.2) & (q1 > 0.05)
    for i in range(len(ok) - 1):
        if ok[i] and ok[i + 1]:
            return ep[i]
    return np.nan


def first_cross(ep, y, thr, above=True):
    ok = (y > thr) if above else (y < thr)
    for i in range(len(ok) - 1):
        if ok[i] and ok[i + 1]:
            return ep[i]
    return np.nan


rows = []
for v, (root, lr, w) in VAR.items():
    for arch in ["gru", "lstm", "rnn"]:
        for seed in (0, 1, 2):
            f = root / "sigma_1" / arch / "joint" / f"seed_{seed}" / "statespace.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f).sort_values("epoch")
            ep = d.epoch.values
            r = {"variant": v, "lr": lr, "width": w, "arch": arch, "seed": seed,
                 "t_integrate": first_cross(ep, d.net_retain_rel_q1.values, 0.1, True),
                 "t_hazard": first_cross(ep, d.dec_hmean_full.values, 0.5, True),
                 "t_invert": first_cross(ep, d.net_retain_rel_q4.values, -0.2, False),
                 "t_gate": first_gate(ep, d.net_retain_rel_q1.values, d.net_retain_rel_q4.values),
                 "final_q1": d.net_retain_rel_q1.values[-1], "final_q4": d.net_retain_rel_q4.values[-1],
                 "final_hR2": d.dec_hmean_full.values[-1], "final_pr": d.pr_full.values[-1]}
            # stage-1 profile: checkpoint just before hazard becomes decodable (or epoch 1)
            th = r["t_hazard"] if np.isfinite(r["t_hazard"]) else ep[-1]
            pre = d[d.epoch <= max(th - 1, ep[1])].iloc[-1]
            r["stage1_q1"], r["stage1_q4"], r["stage1_pr"] = pre.net_retain_rel_q1, pre.net_retain_rel_q4, pre.pr_full
            for c in ("t_integrate", "t_hazard", "t_invert", "t_gate"):
                r[c + "_scaled"] = r[c] * lr / 3e-4
            r["order_hazard_before_invert"] = (r["t_hazard"] <= r["t_gate"]) if np.isfinite(r["t_gate"]) else np.nan
            rows.append(r)
D = pd.DataFrame(rows)
out = R / "robust"
out.mkdir(parents=True, exist_ok=True)
D.to_csv(out / "robust_runs.csv", index=False)
cols = ["t_integrate", "t_hazard", "t_invert", "t_gate", "t_gate_scaled", "stage1_q1", "stage1_q4", "stage1_pr",
        "final_q1", "final_q4", "final_hR2", "final_pr"]
S = D.groupby(["variant", "arch"])[cols].median()
S["n"] = D.groupby(["variant", "arch"]).size()
S["n_gate"] = D.groupby(["variant", "arch"]).t_gate.apply(lambda x: x.notna().sum())
S["n_hazard_first"] = D.groupby(["variant", "arch"]).order_hazard_before_invert.apply(lambda x: (x == True).sum())  # noqa: E712
S.to_csv(out / "robust_summary.csv")
pd.set_option("display.width", 300)
print(S.round(2).to_string())
