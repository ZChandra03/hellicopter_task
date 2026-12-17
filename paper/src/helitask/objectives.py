"""Training objectives.

Each objective names which heads are trained and against which report target.
The loss is the mean of the active heads' binary cross-entropies (as in the
prior ``bce`` runs). Targets are coded 0/1.

* ``joint``        report <- true final state, hazard <- (h >= 0.5)
* ``report``       report <- true final state only
* ``hazard``       hazard <- (h >= 0.5) only
* ``lastev_joint`` report <- sign(last evidence) (heuristic target), plus hazard
* ``nextev``       self-supervised: the report head after each item k = 1..K-1
                   predicts the next evidence sample e_{k+1}. The logit z sets the
                   mixture weight of N(+1, σ) vs N(−1, σ); the loss is the
                   negative log predictive density. No state or hazard labels.
                   The optimum is the Bayesian predictive log-odds of item k+1.
* ``nextpred``     as ``nextev``, but the prediction of e_{k+1} is read out at the
                   last null step before item k+1 arrives (after the 4 null steps
                   that follow item k), not at item k itself.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

OBJECTIVES = {
    #  name           (report target or None, train hazard?)
    "joint": ("true", True),
    "report": ("true", False),
    "hazard": (None, True),
    "lastev_joint": ("lastev", True),
    "nextev": ("nextev", False),
    "nextpred": ("nextev", False),
}


def nextev_loss(rep_at_items: torch.Tensor, next_ev: torch.Tensor, sigma: float) -> torch.Tensor:
    """rep_at_items: (B, K-1) logits after items 1..K-1; next_ev: (B, K-1) items 2..K.

    Negative log of the mixture density sigmoid(z) N(e; 1, σ) + sigmoid(-z) N(e; -1, σ),
    without the constant Gaussian normaliser.
    """
    a = F.logsigmoid(rep_at_items) - (next_ev - 1) ** 2 / (2 * sigma ** 2)
    b = F.logsigmoid(-rep_at_items) - (next_ev + 1) ** 2 / (2 * sigma ** 2)
    return -torch.logaddexp(a, b).mean()


def report_target(objective: str, true_report01: torch.Tensor, lastev01: torch.Tensor):
    kind = OBJECTIVES[objective][0]
    if kind is None:
        return None
    return true_report01 if kind == "true" else lastev01


def objective_loss(objective: str, rep_last: torch.Tensor, haz: torch.Tensor,
                   y_rep_true: torch.Tensor, y_rep_lastev: torch.Tensor,
                   y_haz: torch.Tensor) -> torch.Tensor:
    rep_kind, use_haz = OBJECTIVES[objective]
    losses = []
    if rep_kind is not None:
        y = y_rep_true if rep_kind == "true" else y_rep_lastev
        losses.append(F.binary_cross_entropy_with_logits(rep_last, y))
    if use_haz:
        losses.append(F.binary_cross_entropy_with_logits(haz, y_haz))
    return sum(losses) / len(losses)
