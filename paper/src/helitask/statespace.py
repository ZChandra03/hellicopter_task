"""State-space analyses of a network at one checkpoint.

* ``full_states``: full dynamical state (h, or [h, c] for LSTM) at every step.
* ``pca_fit``: PCA on states at all timesteps (evidence and null steps).
* ``heldout_recon``: variance explained on held-out trials by k PCs.
* ``decode_k``: CV ridge decoding of task variables from the top-k PCs of the
  final state.
* ``functional_dimension``: run the network with its state *confined* to the
  affine top-k PCA subspace after every update, s <- mu + P P^T (F(s, x) - mu),
  and measure how well its outputs match the unconstrained network. The
  smallest k that reproduces the outputs is the dimension the computation
  actually needs (unlike variance-based PR, it ignores high-variance
  dimensions that do not matter for the outputs and counts low-variance ones
  that do).
* ``gating``: hazard gating of the carried-over belief (cf. pre_agent_work
  phase_5 test85), see the function docstring.
* ``subspace_similarity``: principal angles / linear CKA between checkpoints.
"""

from __future__ import annotations

import numpy as np
import torch

from .evaluation import EvalSet
from .features import cv_ridge_r2


@torch.no_grad()
def full_states(model, es: EvalSet, batch_size: int = 250) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(es.x), batch_size):
        xb = es.x[i:i + batch_size]
        out.append((model.run_states(xb) if model.arch == "lstm" else model(xb)[2]).cpu().numpy())
    return np.concatenate(out)  # (N, T, D)


def pca_fit(states: np.ndarray, n_max: int = 20):
    """PCA of states pooled over trials and time. Covariance on the GPU when available."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = torch.as_tensor(states.reshape(-1, states.shape[-1]), dtype=torch.float32, device=dev)
    mu = z.mean(0, dtype=torch.float64).float()
    zc = z - mu
    C = (zc.T @ zc).double().cpu().numpy() / (len(zc) - 1)
    ev, V = np.linalg.eigh(C)
    order = np.argsort(ev)[::-1]
    ev, V = np.clip(ev[order], 0, None), V[:, order]
    return mu.double().cpu().numpy(), ev, V[:, :n_max]


def participation_ratio(ev: np.ndarray) -> float:
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def heldout_recon(states: np.ndarray, ks=(1, 2, 3, 4, 5, 6), seed: int = 0) -> dict:
    """PCA on half of the trials, variance explained on the other half (2-fold avg)."""
    n = len(states)
    perm = np.random.default_rng(seed).permutation(n)
    halves = [perm[: n // 2], perm[n // 2:]]
    res = {k: [] for k in ks}
    for a, b in ((0, 1), (1, 0)):
        mu, _, V = pca_fit(states[halves[a]], max(ks))
        zt = states[halves[b]].reshape(-1, states.shape[-1]).astype(np.float32) - mu.astype(np.float32)
        tot = float((zt.astype(np.float64) ** 2).sum())
        proj2 = ((zt @ V[:, :max(ks)].astype(np.float32)).astype(np.float64) ** 2).sum(0)
        for k in ks:  # V orthonormal: residual = |z|^2 - |V_k^T z|^2
            res[k].append(float(proj2[:k].sum() / tot))
    return {f"recon_k{k}": float(np.mean(v)) for k, v in res.items()}


def decode_k(Xfinal: np.ndarray, targets: dict, folds: np.ndarray, mu, V, ks=(1, 2, 3, 4, 5, 6)) -> dict:
    out = {}
    Z = (Xfinal - mu) @ V
    for name, y in targets.items():
        for k in ks:
            out[f"dec_{name}_k{k}"] = cv_ridge_r2(Z[:, :k], y, folds, alpha=1e-4)
        out[f"dec_{name}_full"] = cv_ridge_r2(Xfinal.astype(np.float64), y, folds)
    return out


@torch.no_grad()
def constrained_outputs(model, es: EvalSet, mu: np.ndarray, V: np.ndarray, k: int, batch_size: int = 500):
    dev = es.x.device
    mu_t = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    P = torch.as_tensor(V[:, :k], dtype=torch.float32, device=dev)
    reps, hazs = [], []
    for i in range(0, len(es.x), batch_size):
        xb = es.x[i:i + batch_size]
        s = torch.zeros(len(xb), model.state_dim, device=dev)
        s = mu_t + ((s - mu_t) @ P) @ P.T
        for t in range(xb.shape[1]):
            s = model.step(xb[:, t], s)
            s = mu_t + ((s - mu_t) @ P) @ P.T
        h = model.readout_h(s)
        reps.append(model.rep_head(h).squeeze(-1))
        hazs.append(model.haz_head(h).squeeze(-1))
    return torch.cat(reps).cpu().numpy(), torch.cat(hazs).cpu().numpy()


@torch.no_grad()
def functional_dimension(model, es: EvalSet, mu, V, rep_full, haz_full, ks=(1, 2, 3, 4, 5, 6, 8)) -> dict:
    """Agreement of confined-network outputs with the full network, per k."""
    out = {}
    for k in ks:
        r, h = constrained_outputs(model, es, mu, V, k)
        out[f"fd_rep_agree_k{k}"] = float(np.mean(np.sign(r) == np.sign(rep_full)))
        out[f"fd_haz_agree_k{k}"] = float(np.mean(np.sign(h) == np.sign(haz_full)))
        out[f"fd_rep_acc_k{k}"] = float(np.mean(np.where(r >= 0, 1, -1) == es.split.true_report))
        out[f"fd_haz_acc_k{k}"] = float(np.mean(np.where(h >= 0, 1, -1) == es.split.true_predict))
    return out


@torch.no_grad()
def gating(model, es: EvalSet, n_bins: int = 4) -> dict:
    """Hazard gating of the carried-over belief (behavioural form).

    Within quartiles of the Bayesian hazard belief before the last item, regress
    the final report logit on the last item's llr and the Bayesian log-odds after
    item K-1 (the belief to be carried over). ``retain_rel = coef(L_{K-1}) /
    coef(llr)`` is scale-free; for the Bayesian observer it falls from positive
    (keep the old state) at low hazard to negative (expect a switch) at h > 0.5.
    Also reported: the same regression for the Bayesian observer itself.
    """
    model.eval()
    zs = []
    for i in range(0, len(es.x), 250):
        zs.append(model(es.x[i:i + 250])[0][:, -1])
    z = torch.cat(zs).cpu().numpy().astype(np.float64)
    b = es.bayes
    llr = b["llr"][:, -1]
    Lprev = np.clip(b["log_odds"][:, -2], -8, 8)
    hz = b["hazard_mean"][:, -2]
    out = _retention_by_bin(z, Lprev, llr, hz, n_bins, "net")
    out.update(_retention_by_bin(b["log_odds"][:, -1], Lprev, llr, hz, n_bins, "bayes"))
    return out


def _retention_by_bin(z, zpre, llr, hz, n_bins, tag):
    edges = np.quantile(hz, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, hz, side="right") - 1, 0, n_bins - 1)
    out = {}
    ret = []
    for j in range(n_bins):
        m = b == j
        A = np.column_stack([zpre[m], llr[m], np.ones(m.sum())])
        coef, *_ = np.linalg.lstsq(A, z[m], rcond=None)
        ret.append(coef[0] / coef[1] if abs(coef[1]) > 1e-9 else np.nan)
        out[f"{tag}_retain_rel_q{j + 1}"] = float(ret[-1])
    # gating index: drop in relative retention from the lowest to the highest hazard quartile
    out[f"{tag}_gating_index"] = float(ret[0] - ret[-1])
    return out


def principal_angles(V1: np.ndarray, V2: np.ndarray) -> np.ndarray:
    s = np.linalg.svd(V1.T @ V2, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return float(hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))
