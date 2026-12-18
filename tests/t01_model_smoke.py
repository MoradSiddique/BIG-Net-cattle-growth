"""Smoke test: simulator shapes, model loss/backward, speed."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from bn_data import simulate, subset  # noqa: E402
from bn_model import BIGNet, ModelCfg  # noqa: E402

cfg = ModelCfg()
b = simulate(4000, cfg.zs, np.random.default_rng(0))
print({k: tuple(v.shape) for k, v in b.items()})
yw, ya = b["y_w"].numpy(), b["y_age"].numpy()
print("sim W1 mean/sd %.1f %.1f  W1 range %.1f-%.1f" % (yw[:, 0].mean(), yw[:, 0].std(), *np.percentile(yw[:, 0], [5, 95])))
adg = (yw[:, 2] - yw[:, 1]) / (ya[:, 2] - ya[:, 1])
print("sim ADG23 mean %.3f sd %.3f" % (adg.mean(), adg.std()))
m = BIGNet(cfg)
print("params", sum(p.numel() for p in m.parameters()))
opt = torch.optim.AdamW(m.parameters(), 1e-3)
t = time.time()
for s in range(40):
    out = m.loss(subset(b, torch.randint(0, 4000, (512,))), sim=True)
    opt.zero_grad()
    out["total"].backward()
    opt.step()
print({k: round(float(v), 3) for k, v in out.items()}, "s/step %.3f" % ((time.time() - t) / 40))
for curve in (False,):
    m2 = BIGNet(ModelCfg(curve=False))
    o = m2.loss(subset(b, torch.arange(64)), sim=True)
    o["total"].backward()
    print("direct head ok", {k: round(float(v), 3) for k, v in o.items()})
