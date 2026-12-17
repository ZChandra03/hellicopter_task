"""Reference observers: the Bayesian ideal observer and simple heuristics.

``bayes_observer`` is a vectorised re-implementation of
``utils/NormativeModel.BayesianObserver`` (flat prior over a discrete hazard
grid, joint filtering of latent state x hazard, Gaussian likelihood with the
true sigma). Truncation of the evidence at +-5 is ignored, as in the original;
the truncation constant is identical for both states, so it cancels.

Decisions follow the original: report = sign of P(s=+1) - 0.5 after all
items; predict = "high hazard" iff E[h | evidence] > 0.5.
"""

from __future__ import annotations

import numpy as np

DEFAULT_HAZARD_GRID = np.arange(0.0, 1.0, 0.05)  # the grid used by all prior work


def bayes_observer(evidence: np.ndarray, sigma: float, mu: float = 1.0,
                   hs: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Run the ideal observer on a batch of trials.

    Returns per-item quantities (shape (N, K)) after each evidence item:
      p_plus        P(s_k = +1 | e_1..e_k)
      log_odds      log P(+1)/P(-1)
      prior_log_odds  predictive log-odds of s_k before seeing e_k
      llr           log-likelihood ratio of e_k
      hazard_mean   E[h | e_1..e_k]
      hazard_sd     sd[h | e_1..e_k]
      p_switch_next predictive P(state switches before the next item)
    and final decisions ``report`` and ``predict`` in {-1, +1}, plus
    ``hazard_post`` (N, K, H).
    """
    ev = np.asarray(evidence, dtype=np.float64)
    hs = DEFAULT_HAZARD_GRID if hs is None else np.asarray(hs, dtype=np.float64)
    n, k = ev.shape
    nh = len(hs)
    # log-likelihoods for state -mu (index 0) and +mu (index 1)
    ll_minus = -0.5 * ((ev + mu) / sigma) ** 2
    ll_plus = -0.5 * ((ev - mu) / sigma) ** 2
    m = np.maximum(ll_minus, ll_plus)
    lik = np.stack([np.exp(ll_minus - m), np.exp(ll_plus - m)], axis=1)  # (N, 2, K)

    L = np.full((n, 2, nh), 1.0 / (2 * nh))  # flat prior over (state, hazard)
    h = hs[None, :]
    p_plus = np.empty((n, k))
    prior_plus = np.empty((n, k))
    hz_mean = np.empty((n, k))
    hz_sd = np.empty((n, k))
    hz_post = np.empty((n, k, nh))
    for i in range(k):
        # transition (the original applies the hazard before each observation,
        # including the first, which is a no-op under the symmetric prior)
        L0 = (1 - h) * L[:, 0] + h * L[:, 1]
        L1 = (1 - h) * L[:, 1] + h * L[:, 0]
        prior_plus[:, i] = L1.sum(axis=1) / (L0.sum(axis=1) + L1.sum(axis=1))
        L = np.stack([L0 * lik[:, 0, i:i + 1], L1 * lik[:, 1, i:i + 1]], axis=1)
        L /= L.sum(axis=(1, 2), keepdims=True)
        ph = L.sum(axis=1)                          # (N, H) hazard posterior
        hz_post[:, i] = ph
        p_plus[:, i] = L[:, 1].sum(axis=1)
        hz_mean[:, i] = ph @ hs
        hz_sd[:, i] = np.sqrt(np.maximum(ph @ hs ** 2 - hz_mean[:, i] ** 2, 0.0))
    eps = 1e-12
    log_odds = np.log(p_plus + eps) - np.log(1 - p_plus + eps)
    prior_log_odds = np.log(prior_plus + eps) - np.log(1 - prior_plus + eps)
    return {
        "p_plus": p_plus,
        "log_odds": log_odds,
        # predictive log-odds for s_k given e_1..e_{k-1}; exactly
        # log_odds[:, k] = prior_log_odds[:, k] + llr(e_k), llr = 2 mu e / sigma^2
        "prior_log_odds": prior_log_odds,
        "llr": 2.0 * mu * ev / sigma ** 2,
        "hazard_mean": hz_mean,
        "hazard_sd": hz_sd,
        "hazard_post": hz_post,
        "report": np.where(p_plus[:, -1] >= 0.5, 1, -1).astype(np.int8),
        "predict": np.where(hz_mean[:, -1] > 0.5, 1, -1).astype(np.int8),
    }


def last_evidence_report(evidence: np.ndarray) -> np.ndarray:
    """The last-evidence heuristic: report the sign of the final sample."""
    return np.where(np.asarray(evidence)[:, -1] >= 0.0, 1, -1).astype(np.int8)


def sign_change_count(evidence: np.ndarray) -> np.ndarray:
    """Number of apparent switches (sign changes) in the evidence sequence."""
    s = np.sign(np.asarray(evidence))
    return (s[:, 1:] != s[:, :-1]).sum(axis=1)


def sign_change_predict(evidence: np.ndarray, threshold: float) -> np.ndarray:
    """Hazard heuristic: predict high hazard iff #sign changes > threshold."""
    return np.where(sign_change_count(evidence) > threshold, 1, -1).astype(np.int8)


def fit_sign_change_threshold(evidence: np.ndarray, true_predict: np.ndarray) -> float:
    """Best threshold for ``sign_change_predict`` on a (training) set."""
    c = sign_change_count(evidence)
    best_t, best_acc = 0.0, -1.0
    for t in np.arange(-0.5, c.max() + 1.0, 1.0):
        acc = np.mean(np.where(c > t, 1, -1) == true_predict)
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    return best_t
