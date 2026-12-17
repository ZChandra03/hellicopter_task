#!/usr/bin/env python3
"""Cross-seed transition timing from per-checkpoint features.

For every run (features.csv from extract_features.py) and metric, estimate
transition times from a smoothed learning curve on the epoch axis (epoch >= 0.5):

* ``lo``  = minimum of the smoothed curve before it reaches its late plateau
  (handles the pre-transition PR dip); ``hi`` = median over the last 5 epochs.
* ``t20/t50/t80`` = first epoch after the minimum at which the smoothed curve
  crosses lo + q*(hi-lo) and stays above it for the next 5 checkpoints.
* A transition is "present" only if hi - lo exceeds a metric-specific amplitude.
* A 4-parameter logistic fit gives ``t0`` and width ``w`` as a check.

Lead/lag: paired within-run differences of t50 (and t20) between metrics,
summarised across seeds (median, bootstrap 95% CI, Wilcoxon signed-rank).

    python scripts/analyze_transitions.py --sigma 1
"""
import argparse
import itertools
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import _path  # noqa: F401,E402
from helitask.data import sigma_key  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
# metric: (min amplitude for a "present" transition, label)
METRICS = {
    "acc_predict": (0.10, "hazard-head accuracy"),
    "dec_hmean": (0.10, "hazard belief decodable (R², final state)"),
    "prior_weight": (0.15, "report prior weight b/a (0=last ev., 1=Bayes)"),
    "bayes_override_rate": (0.15, "sides with Bayes when Bayes ≠ last ev."),
    "acc_report_conflict": (0.08, "report acc. on conflict trials"),
    "dec_prior": (0.10, "history (prior) decodable after last item (R²)"),
    "pr_all": (0.50, "participation ratio (all evidence steps)"),
    "pr_final": (0.50, "participation ratio (final item)"),
}
# head-specific metrics are only meaningful where that head is trained
REPORT_METRICS = {"prior_weight", "bayes_override_rate", "acc_report_conflict"}
HAZARD_METRICS = {"acc_predict"}
VALID = {
    "joint": None,
    "report": lambda m: m not in HAZARD_METRICS,
    "hazard": lambda m: m not in REPORT_METRICS,
    "lastev_joint": None,  # report metrics kept as the heuristic-target control
}
OBJ_ORDER = ["joint", "lastev_joint", "report", "hazard"]
ARCH_ORDER = ["gru", "lstm", "rnn"]
COLORS = {"joint": "#257de0", "lastev_joint": "#f47230", "report": "#00b894", "hazard": "#f2a600"}


def smooth(y, k=5):
    return pd.Series(y).rolling(k, center=True, min_periods=1).median().to_numpy()


def logistic(t, lo, hi, t0, w):
    return lo + (hi - lo) / (1 + np.exp(-(t - t0) / w))


def transition_times(ep, y, amp_min):
    m = ep >= 0.5
    ep, y = ep[m], y[m]
    ys = smooth(y)
    hi = np.median(ys[ep >= ep.max() - 5])
    # minimum before the curve first gets within 20% (of range) of the plateau
    rng = np.nanmax(ys) - np.nanmin(ys)
    near = np.flatnonzero(ys >= hi - 0.2 * max(rng, 1e-9))
    i_end = near[0] if len(near) else len(ys) - 1
    i_min = int(np.nanargmin(ys[: i_end + 1]))
    lo = ys[i_min]
    out = {"lo": lo, "hi": hi, "amp": hi - lo, "present": (hi - lo) >= amp_min, "t_min": ep[i_min]}
    for q in (0.2, 0.5, 0.8):
        thr = lo + q * (hi - lo)
        t = np.nan
        for i in range(i_min, len(ys)):
            if np.all(ys[i:i + 6] >= thr):
                t = ep[i]
                break
        out[f"t{int(q * 100)}"] = t if out["present"] else np.nan
    try:
        p, _ = curve_fit(logistic, ep[i_min:], y[i_min:], p0=[lo, hi, out["t50"] if out["present"] else 8.0, 1.0],
                         bounds=([-np.inf, -np.inf, 0, 0.05], [np.inf, np.inf, 40, 20]), maxfev=20000)
        out.update(fit_t0=p[2] if out["present"] else np.nan, fit_w=p[3] if out["present"] else np.nan)
    except Exception:
        out.update(fit_t0=np.nan, fit_w=np.nan)
    return out


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    r = np.random.default_rng(seed)
    meds = np.median(r.choice(x, (n, len(x))), axis=1)
    return np.percentile(meds, 2.5), np.percentile(meds, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=1.0)
    a = ap.parse_args()
    sk = sigma_key(a.sigma)
    root = PAPER / "results" / "runs" / sk
    out = PAPER / "results" / "transitions" / sk
    out.mkdir(parents=True, exist_ok=True)
    feats = {}
    for f in sorted(root.glob("*/*/seed_*/features.csv")):
        arch, obj, seed = f.parts[-4], f.parts[-3], int(f.parts[-2].split("_")[1])
        feats[(arch, obj, seed)] = pd.read_csv(f)
    print(f"{len(feats)} runs with features")

    rows = []
    for (arch, obj, seed), df in feats.items():
        ep = df.epoch.to_numpy()
        for met, (amp, _) in METRICS.items():
            if met not in df or (VALID[obj] is not None and not VALID[obj](met)):
                continue
            tt = transition_times(ep, df[met].to_numpy(float), amp)
            rows.append({"arch": arch, "objective": obj, "seed": seed, "metric": met, **tt,
                         "final": df[met].iloc[-5:].mean(), "at_ep1": df.loc[(df.epoch - 1).abs().idxmin(), met]})
    tt = pd.DataFrame(rows)
    tt.to_csv(out / "transition_times.csv", index=False)

    # summary: per arch/objective/metric
    summ = (tt.groupby(["arch", "objective", "metric"])
            .agg(n=("seed", "size"), n_present=("present", "sum"),
                 at_ep1_med=("at_ep1", "median"), final_med=("final", "median"),
                 final_q25=("final", lambda x: x.quantile(.25)), final_q75=("final", lambda x: x.quantile(.75)),
                 t20_med=("t20", "median"), t50_med=("t50", "median"),
                 t50_q25=("t50", lambda x: x.quantile(.25)), t50_q75=("t50", lambda x: x.quantile(.75)),
                 t80_med=("t80", "median"))
            .reset_index())
    summ.to_csv(out / "transition_summary.csv", index=False)

    # paired lead/lag (B - A) within runs
    pairs = [("acc_predict", "pr_all"), ("acc_predict", "pr_final"), ("acc_predict", "prior_weight"),
             ("acc_predict", "bayes_override_rate"), ("acc_predict", "acc_report_conflict"),
             ("dec_hmean", "pr_all"), ("dec_hmean", "prior_weight"), ("dec_hmean", "dec_prior"),
             ("prior_weight", "pr_all"), ("acc_predict", "dec_hmean")]
    ll = []
    wide = tt.pivot_table(index=["arch", "objective", "seed"], columns="metric", values=["t20", "t50"])
    for (arch, obj), g in wide.groupby(level=[0, 1]):
        for A, B in pairs:
            for q in ("t20", "t50"):
                if (q, A) not in g or (q, B) not in g:
                    continue
                d = (g[(q, B)] - g[(q, A)]).to_numpy()
                d = d[np.isfinite(d)]
                if len(d) == 0:
                    continue
                lo_, hi_ = boot_ci(d)
                p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
                ll.append({"arch": arch, "objective": obj, "A": A, "B": B, "q": q, "n": len(d),
                           "median_B_minus_A": np.median(d), "ci_lo": lo_, "ci_hi": hi_,
                           "frac_B_after_A": np.mean(d > 0), "wilcoxon_p": p})
    ll = pd.DataFrame(ll)
    ll.to_csv(out / "lead_lag.csv", index=False)

    # ---------------------------------------------------------------- figures
    plot_mets = ["acc_predict", "dec_hmean", "prior_weight", "acc_report_conflict", "pr_all", "dec_prior"]
    for arch in ARCH_ORDER:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for ax, met in zip(axes.flat, plot_mets):
            for obj in OBJ_ORDER:
                curves = [feats[k] for k in feats if k[0] == arch and k[1] == obj]
                if not curves or (VALID[obj] is not None and not VALID[obj](met)):
                    continue
                ep = curves[0].epoch.to_numpy()
                Y = np.stack([c[met].to_numpy(float) for c in curves])
                for y in Y:
                    ax.plot(ep, y, color=COLORS[obj], lw=0.5, alpha=0.25)
                ax.plot(ep, np.median(Y, 0), color=COLORS[obj], lw=2, label=obj)
            ax.set_title(METRICS[met][1], fontsize=9)
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(0, 30)
            ax.grid(alpha=0.2)
        for ax in axes[1]:
            ax.set_xlabel("epoch (symlog)")
        handles = {l: h for ax in axes.flat for h, l in zip(*ax.get_legend_handles_labels())}
        fig.legend(handles.values(), handles.keys(), loc="upper right", fontsize=8, frameon=False, ncol=4)
        fig.suptitle(f"{arch.upper()}  {sk}: learning curves (thin = seeds, thick = median)")
        fig.tight_layout()
        fig.savefig(out / f"curves_{arch}.png", dpi=130)
        plt.close(fig)

    # event-aligned: align each joint-objective run on its own t50(acc_predict)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    al_mets = ["acc_predict", "pr_all", "prior_weight", "acc_report_conflict"]
    acolors = {"gru": "#257de0", "lstm": "#f47230", "rnn": "#00b894"}
    for arch in ARCH_ORDER:
        for ax, met in zip(axes, al_mets):
            grid = np.linspace(-6, 10, 161)
            Ys = []
            for (ar, obj, seed), df in feats.items():
                if ar != arch or obj != "joint":
                    continue
                t50 = tt.query("arch==@ar and objective==@obj and seed==@seed and metric=='acc_predict'").t50.iloc[0]
                if not np.isfinite(t50):
                    continue
                Ys.append(np.interp(grid, df.epoch - t50, smooth(df[met].to_numpy(float), 3), left=np.nan, right=np.nan))
            if Ys:
                Ys = np.array(Ys)
                med = np.nanmedian(Ys, 0)
                q1, q3 = np.nanpercentile(Ys, 25, 0), np.nanpercentile(Ys, 75, 0)
                ax.fill_between(grid, q1, q3, color=acolors[arch], alpha=0.15, lw=0)
                ax.plot(grid, med, color=acolors[arch], lw=2, label=f"{arch} (n={len(Ys)})")
            ax.axvline(0, color="#999", lw=0.8, ls="--")
            ax.set_title(METRICS[met][1], fontsize=9)
            ax.set_xlabel("epochs relative to hazard transition t50")
            ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{sk}, joint objective: curves aligned to each run's hazard-accuracy transition (median, IQR)")
    fig.tight_layout()
    fig.savefig(out / "aligned_joint.png", dpi=130)
    plt.close(fig)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(summ.round(3).to_string(index=False))
    print(ll.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
