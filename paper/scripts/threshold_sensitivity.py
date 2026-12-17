#!/usr/bin/env python3
"""Sensitivity of the stage-order conclusions to the event thresholds.

Grid over:
  q1 threshold for t_integrate        {0.05, 0.10, 0.15}
  hazard R^2 threshold for t_hazard    {0.3, 0.4, 0.5, 0.6, 0.7}
  q4 threshold for t_gate              {-0.10, -0.15, -0.20, -0.25}
  (t_gate also needs q1 > 0.05; persistence: 2 consecutive checkpoints)
For each sigma x arch (joint objective) and threshold combination, reports
  frac_hazard_first   fraction of runs with both events where t_hazard <= t_gate
  frac_integrate_first fraction with t_integrate < t_gate
  n_gate              runs reaching gating
Writes results/stage_order/threshold_sensitivity.csv and a compact summary.

    python scripts/threshold_sensitivity.py
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]


def first(ep, ok):
    for i in range(len(ok) - 1):
        if ok[i] and ok[i + 1]:
            return ep[i]
    return np.nan


runs = []
for s in (1, 2, 3):
    for f in sorted((PAPER / "results" / "runs" / f"sigma_{s}").glob("*/joint/seed_*/statespace.csv")):
        d = pd.read_csv(f).sort_values("epoch")
        runs.append((s, f.parts[-4], d.epoch.values, d.net_retain_rel_q1.values, d.net_retain_rel_q4.values,
                     d.dec_hmean_full.values))
rows = []
for tq1, th, tq4 in itertools.product((0.05, 0.10, 0.15), (0.3, 0.4, 0.5, 0.6, 0.7), (-0.10, -0.15, -0.20, -0.25)):
    ev = {}
    for s, arch, ep, q1, q4, hr in runs:
        ti = first(ep, q1 > tq1)
        thz = first(ep, hr > th)
        tg = first(ep, (q4 < tq4) & (q1 > 0.05))
        ev.setdefault((s, arch), []).append((ti, thz, tg))
    for (s, arch), L in ev.items():
        A = np.array(L, dtype=float)
        g = np.isfinite(A[:, 2])
        bh = g & np.isfinite(A[:, 1])
        bi = g & np.isfinite(A[:, 0])
        rows.append({"q1_thr": tq1, "hazard_thr": th, "q4_thr": tq4, "sigma": s, "arch": arch, "n": len(A),
                     "n_gate": int(g.sum()),
                     "frac_hazard_first": float((A[bh, 1] <= A[bh, 2]).mean()) if bh.any() else np.nan,
                     "n_both_hazard": int(bh.sum()),
                     "frac_integrate_first": float((A[bi, 0] < A[bi, 2]).mean()) if bi.any() else np.nan,
                     "median_gate_minus_integrate": float(np.median(A[bi, 2] - A[bi, 0])) if bi.any() else np.nan})
D = pd.DataFrame(rows)
out = PAPER / "results" / "stage_order"
D.to_csv(out / "threshold_sensitivity.csv", index=False)
S = D.groupby(["sigma", "arch"]).agg(
    hazard_first_min=("frac_hazard_first", "min"), hazard_first_med=("frac_hazard_first", "median"),
    integrate_first_min=("frac_integrate_first", "min"), integrate_first_med=("frac_integrate_first", "median"),
    n_gate_min=("n_gate", "min"), n_gate_max=("n_gate", "max"))
S.to_csv(out / "threshold_sensitivity_summary.csv")
pd.set_option("display.width", 250)
print(S.round(2).to_string())
# sigma 1: hazard-first fraction by hazard threshold (min over the other two)
print(D[D.sigma == 1].groupby(["arch", "hazard_thr"]).frac_hazard_first.min().unstack().round(2))
print(D[D.sigma == 2].groupby(["arch", "q1_thr"]).frac_integrate_first.min().unstack().round(2))
