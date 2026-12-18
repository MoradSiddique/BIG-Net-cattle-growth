"""Naive forecasts on simulated animals, to judge the pretraining validation MAE."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from bn_data import simulate  # noqa: E402

b = simulate(5000, 32, np.random.default_rng(8))
last = (b["vis_valid"].sum(1) - 1).numpy()
yw, ya, bw = b["y_w"].numpy(), b["y_age"].numpy(), b["bw"].numpy()
i = np.arange(len(last))
tgt = yw[i, last]
w_last = yw[i, last - 1]
a_last, a_tgt = ya[i, last - 1], ya[i, last]
prev_w = np.where(last == 2, yw[i, 0], bw)
prev_a = np.where(last == 2, ya[i, 0], 0.0)
trend = (w_last - prev_w) / (a_last - prev_a)
for name, p in [("carry forward", w_last), ("linear trend", w_last + trend * (a_tgt - a_last)),
                ("mean ADG 0.35", w_last + 0.35 * (a_tgt - a_last))]:
    for L in (1, 2):
        m = last == L
        print(f"{name:15s} last=M{L}: MAE {np.abs(p[m] - tgt[m]).mean():.2f} kg")
