"""Per-checkpoint features of a trained run (behaviour + geometry + decoding).

For each checkpoint on the validation set:

* behaviour regressions
  - report logit z ~ a*llr(e_K) + b*prior(K) + c, where llr is the last
    item's log-likelihood ratio and prior is the Bayesian *predictive*
    log-odds before the last item (exactly: Bayes log-odds = llr + prior).
    ``prior_weight = b / a`` is 0 for the last-evidence heuristic and 1 for
    the Bayesian observer (any monotone rescaling of the logit cancels).
  - hazard logit ~ logit(E_Bayes[h]) and ~ #sign changes (correlations).
* geometry of hidden states at evidence steps ("all") and at the last item
  ("final"): participation ratio, top-10 variance fractions.
* cross-validated linear decoding (ridge, 5 folds) from the final hidden state
  of: Bayes log-odds, Bayes predictive prior log-odds, Bayes hazard mean, last
  evidence.
"""

from __future__ import annotations

import numpy as np
import torch

from .evaluation import EvalSet, hidden_at_evidence
from .observers import sign_change_count


def _eig(z: np.ndarray) -> np.ndarray:
    z = z.reshape(-1, z.shape[-1]).astype(np.float64)
    z = z - z.mean(0)
    ev = np.linalg.eigvalsh(z.T @ z / max(len(z) - 1, 1))[::-1]
    return np.clip(ev, 0, None)


def pr_from_eig(ev: np.ndarray) -> float:
    s2 = float((ev ** 2).sum())
    return float(ev.sum() ** 2 / s2) if s2 > 0 else float("nan")


def cv_ridge_r2(X: np.ndarray, y: np.ndarray, folds: np.ndarray, alpha: float = 1e-2) -> float:
    """Cross-validated R^2 of ridge regression (features standardised per fold)."""
    pred = np.empty_like(y, dtype=np.float64)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        A = (X[tr] - mu) / sd
        ym = y[tr].mean()
        w = np.linalg.solve(A.T @ A + alpha * len(A) * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        pred[te] = ((X[te] - mu) / sd) @ w + ym
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def _lstsq(cols, y):
    A = np.column_stack(cols + [np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return coef, float(r2)


def _corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


class FeatureContext:
    def __init__(self, es: EvalSet, n_folds: int = 5, seed: int = 0):
        self.es = es
        b = es.bayes
        self.llr = b["llr"][:, -1]
        self.prior = b["prior_log_odds"][:, -1]
        self.logodds = np.clip(b["log_odds"][:, -1], -10, 10)
        self.hmean = b["hazard_mean"][:, -1]
        self.hlogit = np.log(self.hmean / (1 - self.hmean))
        self.lastev = es.split.evidence[:, -1]
        self.nswitch = sign_change_count(es.split.evidence).astype(float)
        rng = np.random.default_rng(seed)
        self.folds = rng.permutation(np.arange(len(self.llr)) % n_folds)


@torch.no_grad()
def checkpoint_features(model, ctx: FeatureContext) -> tuple[dict, np.ndarray, np.ndarray]:
    """Returns (feature dict, final report logits, hazard logits)."""
    es = ctx.es
    model.eval()
    reps, hazs = [], []
    for i in range(0, len(es.x), 250):
        r, h, _ = model(es.x[i:i + 250])
        reps.append(r[:, -1])
        hazs.append(h)
    z = torch.cat(reps).cpu().numpy().astype(np.float64)
    zh = torch.cat(hazs).cpu().numpy().astype(np.float64)
    H = hidden_at_evidence(model, es)  # (N, K, n)
    out: dict = {}
    (a, b, c), r2 = _lstsq([ctx.llr, ctx.prior], z)
    out.update(rep_w_llr=a, rep_w_prior=b, rep_bias=c, rep_fit_r2=r2,
               prior_weight=b / a if abs(a) > 1e-6 else np.nan,
               rep_corr_bayes=_corr(z, ctx.logodds), rep_corr_lastev=_corr(z, ctx.lastev))
    out.update(haz_corr_bayes=_corr(zh, ctx.hlogit), haz_corr_nswitch=_corr(zh, ctx.nswitch))
    (wb, wn, _), r2h = _lstsq([ctx.hlogit, ctx.nswitch], zh)
    out.update(haz_w_bayes=wb, haz_w_nswitch=wn, haz_fit_r2=r2h)
    ev_all, ev_fin = _eig(H), _eig(H[:, -1])
    out.update(pr_all=pr_from_eig(ev_all), pr_final=pr_from_eig(ev_fin),
               total_var_all=float(ev_all.sum()), total_var_final=float(ev_fin.sum()))
    for i in range(10):
        out[f"vf_all_{i + 1}"] = float(ev_all[i] / ev_all.sum()) if ev_all.sum() > 0 else np.nan
        out[f"vf_final_{i + 1}"] = float(ev_fin[i] / ev_fin.sum()) if ev_fin.sum() > 0 else np.nan
    Xf = H[:, -1].astype(np.float64)
    for name, y in (("logodds", ctx.logodds), ("prior", ctx.prior), ("hmean", ctx.hmean),
                    ("lastev", ctx.lastev)):
        out[f"dec_{name}"] = cv_ridge_r2(Xf, y, ctx.folds)
    return out, z.astype(np.float32), zh.astype(np.float32)
