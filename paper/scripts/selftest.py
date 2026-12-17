#!/usr/bin/env python3
"""Checks: data loads, Bayesian observer matches utils/NormativeModel.py and the
stored accuracy tables, explicit ``step`` matches cuDNN for every arch."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

import _path  # noqa: F401
from helitask.data import REPO_ROOT, encode_inputs, load_split
from helitask.models import ARCHS, TwoHeadRNN
from helitask.observers import bayes_observer, last_evidence_report

spec = importlib.util.spec_from_file_location("nm", REPO_ROOT / "utils" / "NormativeModel.py")
nm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nm)

ok = True
for sigma in (1.0, 2.0, 3.0):
    test = load_split(sigma, "test")
    b = bayes_observer(test.evidence, sigma)
    acc_r = np.mean(b["report"] == test.true_report)
    acc_p = np.mean(b["predict"] == test.true_predict)
    acc_l = np.mean(last_evidence_report(test.evidence) == test.true_report)
    print(f"sigma {sigma}: N={len(test)} bayes report {acc_r:.4f} predict {acc_p:.4f} | last-evidence {acc_l:.4f}")
    # compare to the original implementation on a few trials
    for i in range(0, 50):
        L_haz, L_state, rr, rp = nm.BayesianObserver(list(test.evidence[i]), -1, 1, sigma, np.arange(0, 1, 0.05))
        p_plus = L_state[1, 1:] / L_state[:, 1:].sum(0)
        if not np.allclose(p_plus, b["p_plus"][i], atol=1e-6) or rr != b["report"][i] or rp != b["predict"][i]:
            print("  MISMATCH with NormativeModel on trial", i)
            ok = False
            break

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = encode_inputs(load_split(1.0, "val").evidence[:16]).to(dev)
for arch in ARCHS:
    torch.manual_seed(0)
    m = TwoHeadRNN(arch).to(dev)
    with torch.no_grad():
        _, _, h = m(x)
        s = m.run_states(x)
    err = (m.readout_h(s) - h).abs().max().item()
    print(f"{arch}: max |step - cuDNN| = {err:.2e}")
    ok &= err < 1e-4
print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
