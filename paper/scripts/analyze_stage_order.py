#!/usr/bin/env python3
"""Order of (i) hazard-blind integration and (ii) hazard gating, per run.

From statespace.csv (gating regression by Bayes-hazard quartile):
  t_integrate = first epoch at which retention in the lowest-hazard quartile
                (q1) exceeds +0.1 and stays above it at the next checkpoint
  t_invert    = first epoch at which retention in the highest-hazard quartile
                (q4) falls below -0.2 (Bayes: -0.34) and stays below it at the next checkpoint
A hazard-blind leaky integrator has q1 > 0 and q4 > 0; only a hazard-gated
update gives q4 < 0. Also: t_hazard = first epoch with full-state hazard
decoding R^2 > 0.5 (same persistence rule).

Writes results/stage_order/stage_order.csv and a summary across sigmas.

    python scripts/analyze_stage_order.py --sigmas 1 2 3 --objective joint report
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PAPER = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--sigmas", nargs="*", type=int, default=[1, 2, 3])
ap.add_argument("--objective", nargs="*", default=["joint", "report"])
a = ap.parse_args()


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
for s in a.sigmas:
    for f in sorted((PAPER / "results" / "runs" / f"sigma_{s}").glob("*/*/seed_*/statespace.csv")):
        arch, obj, seed = f.parts[-4], f.parts[-3], int(f.parts[-2].split("_")[1])
        if obj not in a.objective:
            continue
        d = pd.read_csv(f).sort_values("epoch")
        ep = d.epoch.values
        rows.append({"sigma": s, "arch": arch, "objective": obj, "seed": seed,
                     "t_integrate": first_cross(ep, d.net_retain_rel_q1.values, 0.1, True),
                     "t_invert": first_cross(ep, d.net_retain_rel_q4.values, -0.2, False),
                 "t_gate": first_gate(ep, d.net_retain_rel_q1.values, d.net_retain_rel_q4.values),
                     "t_hazard": first_cross(ep, d.dec_hmean_full.values, 0.5, True),
                     "final_q1": d.net_retain_rel_q1.values[-1], "final_q4": d.net_retain_rel_q4.values[-1]})
D = pd.DataFrame(rows)
out = PAPER / "results" / "stage_order"
out.mkdir(parents=True, exist_ok=True)
D.to_csv(out / "stage_order.csv", index=False)
summ = []
for (s, arch, obj), g in D.groupby(["sigma", "arch", "objective"]):
    r = {"sigma": s, "arch": arch, "objective": obj, "n": len(g)}
    for c in ["t_integrate", "t_invert", "t_hazard"]:
        r[f"{c}_med"] = g[c].median()
        r[f"{c}_n"] = int(g[c].notna().sum())
    for x, y in (("t_integrate", "t_invert"), ("t_hazard", "t_invert")):
        gg = g.dropna(subset=[x, y])
        dd = gg[y] - gg[x]
        r[f"{y}-{x}_med"] = dd.median() if len(dd) else np.nan
        r[f"{y}-{x}_frac_pos"] = float((dd > 0).mean()) if len(dd) else np.nan
        try:
            r[f"{y}-{x}_p"] = wilcoxon(dd).pvalue if len(dd) >= 5 and (dd != 0).any() else np.nan
        except ValueError:
            r[f"{y}-{x}_p"] = np.nan
    r["final_q4_med"] = g.final_q4.median()
    summ.append(r)
S = pd.DataFrame(summ)
S.to_csv(out / "stage_order_summary.csv", index=False)
pd.set_option("display.width", 300)
print(S.round(3).to_string(index=False))
