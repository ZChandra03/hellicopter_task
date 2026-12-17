"""Quick check of nextev runs: correlation of the predictive logit with Bayes predictive log-odds."""
import sys
import numpy as np, pandas as pd, torch, json
from pathlib import Path
import _path  # noqa
from helitask.data import load_split
from helitask.evaluation import EvalSet
from helitask.models import TwoHeadRNN
from helitask.objectives import nextev_loss
d = Path(sys.argv[1]); sig = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
dev = torch.device("cuda"); es = EvalSet(load_split(sig, "val"), dev); b = es.bayes; idx = es.ev_idx
cfg = json.loads((d / "config.json").read_text()); man = pd.read_csv(d / "manifest.csv")
m = TwoHeadRNN(cfg["arch"], 2, cfg["n_rnn"]).to(dev)
tgt = np.clip(b["prior_log_odds"][:, 1:], -20, 20)
nxt = es.x[:, idx[1:], 0]
for ep in [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]:
    st = int(man.step.iloc[(man.epoch - ep).abs().idxmin()])
    m.load_state_dict(torch.load(d / f"ckpt/step_{st:06d}.pt", map_location=dev))
    with torch.no_grad():
        z = m(es.x)[0][:, idx[:-1]]
    loss = float(nextev_loss(z, nxt, sig)); z = z.cpu().numpy()
    print(f"ep {ep:4.1f} loss {loss:.4f} corr {np.corrcoef(z.ravel(), tgt.ravel())[0,1]:.3f} sign-agree {np.mean(np.sign(z)==np.sign(tgt)):.3f}")
