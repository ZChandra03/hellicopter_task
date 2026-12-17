#!/usr/bin/env python3
"""Heuristic-stage vs Bayesian-stage state space, across seeds.

Inputs: statespace.csv (extract_statespace.py) and the transition table from
analyze_transitions.py. Stages per run:

* heuristic stage: the checkpoint 1 epoch before the behavioural onset (t20 of
  hazard-head accuracy; for report-only runs t20 of the report prior weight),
  but not before epoch 1; epoch 3 if there is no transition.
* Bayesian stage: the final checkpoint.

Outputs in results/statespace/<sigma>/: stage_table.csv (per run x stage),
stage_summary.csv (median and IQR across seeds), event-aligned time courses,
and figures.

    python scripts/analyze_statespace.py --sigma 1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import _path  # noqa: F401,E402
from helitask.data import sigma_key  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ARCHS = ["gru", "lstm", "rnn"]
OBJS = ["joint", "lastev_joint", "report", "hazard"]
ACOL = {"gru": "#257de0", "lstm": "#f47230", "rnn": "#00b894"}
OCOL = {"joint": "#257de0", "lastev_joint": "#f47230", "report": "#00b894", "hazard": "#f2a600"}
KS = [1, 2, 3, 4, 5, 6]
FDK = [1, 2, 3, 4, 6, 8]


def func_dim(row, head="rep", thr=0.95):
    for k in FDK:
        if row[f"fd_{head}_agree_k{k}"] >= thr:
            return k
    return np.nan  # > 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=1.0)
    a = ap.parse_args()
    sk = sigma_key(a.sigma)
    root = PAPER / "results" / "runs" / sk
    out = PAPER / "results" / "statespace" / sk
    out.mkdir(parents=True, exist_ok=True)
    tt = pd.read_csv(PAPER / "results" / "transitions" / sk / "transition_times.csv")

    data = {}
    for f in sorted(root.glob("*/*/seed_*/statespace.csv")):
        arch, obj, seed = f.parts[-4], f.parts[-3], int(f.parts[-2].split("_")[1])
        d = pd.read_csv(f)
        d["fdim_rep"] = d.apply(func_dim, axis=1)
        d["fdim_haz"] = d.apply(lambda r: func_dim(r, "haz"), axis=1)
        data[(arch, obj, seed)] = d
    print(len(data), "runs with statespace")

    # ----------------------------------------------------------- stage table
    rows = []
    for (arch, obj, seed), d in data.items():
        anchor = "prior_weight" if obj == "report" else "acc_predict"
        q = tt.query("arch==@arch and objective==@obj and seed==@seed and metric==@anchor")
        t20 = q.t20.iloc[0] if len(q) else np.nan
        e_h = max(1.0, t20 - 1.0) if np.isfinite(t20) else 3.0
        i_h = (d.epoch - e_h).abs().idxmin()
        for stage, i in (("heuristic", i_h), ("bayesian", d.index[-1])):
            rows.append({"arch": arch, "objective": obj, "seed": seed, "stage": stage, **d.loc[i].to_dict()})
    st = pd.DataFrame(rows)
    st.to_csv(out / "stage_table.csv", index=False)
    keys = (["epoch", "pr_full"] + [f"recon_k{k}" for k in KS]
            + [f"dec_{v}_k{k}" for v in ("logodds", "hmean", "prior", "lastev") for k in (1, 2, 3)]
            + [f"dec_{v}_full" for v in ("logodds", "hmean", "prior", "lastev")]
            + ["fdim_rep", "fdim_haz", "net_gating_index"] + [f"net_retain_rel_q{j}" for j in range(1, 5)]
            + ["bayes_gating_index"] + [f"bayes_retain_rel_q{j}" for j in range(1, 5)])
    summ = []
    for (arch, obj), g in st.groupby(["arch", "objective"]):
        for k in keys:
            h = g[g.stage == "heuristic"].set_index("seed")[k]
            b = g[g.stage == "bayesian"].set_index("seed")[k]
            dlt = (b - h).dropna()
            summ.append({"arch": arch, "objective": obj, "metric": k, "n": len(dlt),
                         "heur_med": h.median(), "heur_q25": h.quantile(.25), "heur_q75": h.quantile(.75),
                         "bayes_med": b.median(), "bayes_q25": b.quantile(.25), "bayes_q75": b.quantile(.75),
                         "delta_med": dlt.median(),
                         "wilcoxon_p": wilcoxon(dlt).pvalue if len(dlt) >= 5 and np.any(dlt != 0) else np.nan})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "stage_summary.csv", index=False)

    # ------------------------------------------------ figure 1: stage profiles
    fig, axes = plt.subplots(len(ARCHS), 5, figsize=(19, 3.4 * len(ARCHS)), squeeze=False)
    for r, arch in enumerate(ARCHS):
        g = st[(st.arch == arch) & (st.objective == "joint")]
        if g.empty:
            continue
        for stage, ls in (("heuristic", "--"), ("bayesian", "-")):
            s = g[g.stage == stage]
            ax = axes[r, 0]
            ax.plot(KS, s[[f"recon_k{k}" for k in KS]].median(), ls, color="#333", marker="o", label=stage)
            ax.set_title(f"{arch.upper()}: held-out variance explained by k PCs", fontsize=9)
            for c, (v, lab) in enumerate((("logodds", "Bayes belief"), ("hmean", "Bayes hazard"), ("prior", "carried-over prior"))):
                ax = axes[r, 1]
                ax.plot([1, 2, 3], s[[f"dec_{v}_k{k}" for k in (1, 2, 3)]].median(), ls, marker="o",
                        color=["#257de0", "#f47230", "#00b894"][c], label=f"{lab} ({stage})")
            axes[r, 1].set_title("decoding R² from top-k PCs (final state)", fontsize=9)
            ax = axes[r, 2]
            ax.plot(FDK, s[[f"fd_rep_agree_k{k}" for k in FDK]].median(), ls, marker="o", color="#257de0", label=f"report ({stage})")
            ax.plot(FDK, s[[f"fd_haz_agree_k{k}" for k in FDK]].median(), ls, marker="o", color="#f2a600", label=f"hazard ({stage})")
            ax.set_title("output agreement when confined to top-k PCs", fontsize=9)
            ax = axes[r, 3]
            ax.plot(range(1, 5), s[[f"net_retain_rel_q{j}" for j in range(1, 5)]].median(), ls, marker="o", color="#333", label=f"network ({stage})")
        bq = g[g.stage == "bayesian"][[f"bayes_retain_rel_q{j}" for j in range(1, 5)]].median()
        axes[r, 3].plot(range(1, 5), bq, color="#ec4647", marker="s", label="Bayes observer")
        axes[r, 3].axhline(0, color="#999", lw=0.6)
        axes[r, 3].set_title("weight on previous belief / weight on last llr\nby hazard-belief quartile", fontsize=9)
        ax = axes[r, 4]
        for stage, ls in (("heuristic", "--"), ("bayesian", "-")):
            s = g[g.stage == stage]
            ax.plot(range(1, 7), s[[f"vf_{i}" for i in range(1, 7)]].median(), ls, marker="o", color="#333", label=stage)
        ax.set_yscale("log")
        ax.set_title("PCA variance fractions (all timesteps)", fontsize=9)
        for ax in axes[r]:
            ax.grid(alpha=0.2)
            ax.legend(fontsize=6.5, frameon=False)
    axes[-1, 0].set_xlabel("k")
    axes[-1, 2].set_xlabel("k")
    axes[-1, 3].set_xlabel("hazard quartile")
    fig.suptitle(f"{sk}, joint objective: heuristic stage (dashed) vs Bayesian stage (solid); medians over seeds")
    fig.tight_layout()
    fig.savefig(out / "stage_profiles_joint.png", dpi=130)
    plt.close(fig)

    # ---------------------------------- figure 2: time courses, all objectives
    mets = [("pr_full", "participation ratio"), ("recon_k2", "held-out var. by 2 PCs"),
            ("dec_hmean_k2", "hazard decodable from top-2 PCs"), ("dec_hmean_full", "hazard decodable (full)"),
            ("fdim_rep", "functional dim. of report (≥95%)"), ("net_gating_index", "hazard gating index (Bayes≈0.7)"),
            ("var_outside_ref2", "variance outside epoch-3 top-2 plane"), ("angles_fin3_mean", "angle to final top-3 subspace (deg)")]
    for arch in ARCHS:
        fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True)
        for ax, (m, lab) in zip(axes.flat, mets):
            for obj in OBJS:
                runs = [d for k, d in data.items() if k[0] == arch and k[1] == obj]
                if not runs:
                    continue
                Y = np.stack([d[m].to_numpy(float) for d in runs])
                ep = runs[0].epoch.to_numpy()
                ax.plot(ep, np.nanmedian(Y, 0), color=OCOL[obj], lw=2, label=f"{obj} (n={len(runs)})")
                ax.fill_between(ep, np.nanpercentile(Y, 25, 0), np.nanpercentile(Y, 75, 0), color=OCOL[obj], alpha=0.12, lw=0)
            ax.set_title(lab, fontsize=9)
            ax.grid(alpha=0.2)
        for ax in axes[1]:
            ax.set_xlabel("epoch")
        axes[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle(f"{arch.upper()} {sk}: state-space metrics over training (median, IQR over seeds)")
        fig.tight_layout()
        fig.savefig(out / f"timecourse_{arch}.png", dpi=130)
        plt.close(fig)

    # ---------------- event-aligned (joint): align to t50 of hazard-head accuracy
    al = []
    for (arch, obj, seed), d in data.items():
        if obj != "joint":
            continue
        q = tt.query("arch==@arch and objective==@obj and seed==@seed and metric=='acc_predict'")
        if not len(q) or not np.isfinite(q.t50.iloc[0]):
            continue
        t50 = q.t50.iloc[0]
        dd = d.copy()
        dd["rel_epoch"] = dd.epoch - t50
        dd["arch"], dd["seed"] = arch, seed
        al.append(dd)
    if al:
        al = pd.concat(al)
        al.to_csv(out / "aligned_joint.csv", index=False)
        fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
        for ax, (m, lab) in zip(axes, [mets[2], mets[0], mets[4], mets[5]]):
            for arch in ARCHS:
                g = al[al.arch == arch]
                if g.empty:
                    continue
                b = g.assign(bin=(g.rel_epoch * 2).round() / 2).groupby("bin")[m]
                med = b.median()
                med = med[(med.index >= -6) & (med.index <= 12)]
                q1 = b.quantile(.25).loc[med.index]
                q3 = b.quantile(.75).loc[med.index]
                ax.plot(med.index, med, color=ACOL[arch], lw=2, label=arch)
                ax.fill_between(med.index, q1, q3, color=ACOL[arch], alpha=0.12, lw=0)
            ax.axvline(0, color="#999", ls="--", lw=0.8)
            ax.set_title(lab, fontsize=9)
            ax.set_xlabel("epochs from hazard-accuracy t50")
            ax.grid(alpha=0.2)
        axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "aligned_statespace_joint.png", dpi=130)
        plt.close(fig)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 2000)
    show = summ[summ.metric.isin(["epoch", "pr_full", "recon_k1", "recon_k2", "recon_k3", "dec_hmean_k2", "dec_hmean_full",
                                  "dec_logodds_k2", "dec_logodds_k3", "dec_prior_full", "fdim_rep", "fdim_haz", "net_gating_index"])]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
