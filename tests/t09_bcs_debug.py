"""Debug the ordinal BCS head on fold 0 (May origin, records only, one member, no pretraining)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from bn_common import BCS_LEVELS  # noqa: E402
from bn_data import real_batch  # noqa: E402
from bn_model import ModelCfg  # noqa: E402
from bn_train import fit_member  # noqa: E402
from lgs_data import load_wide, repeated_folds  # noqa: E402

w = load_wide()
_, _, tr, te = next(repeated_folds(len(w), 1))
print("mean dBCS M2->M3 train %.3f  test %.3f" % ((w.bcs_m3 - w.bcs_m2).values[tr].mean(), (w.bcs_m3 - w.bcs_m2).values[te].mean()))
cfg = ModelCfg(use_views=False)
b = real_batch(w, tr, None, 2, 3, 3)
for steps in (200, 600):
    m = fit_member(cfg, b, None, steps, 5e-4, 0)
    for name, rows in (("train", tr), ("test", te)):
        bb = real_batch(w, rows, None, 2, 0, 3)
        mu, sig, pb, _, _ = m.predict(bb, bb["y_age"])
        pb = pb.numpy()
        lv = np.asarray(BCS_LEVELS)
        mean = (pb * lv).sum(-1)
        y = np.stack([w[f"bcs_m{t}"].values[rows] for t in (1, 2, 3)], 1)
        print(f"steps {steps} {name}: pred mean BCS per visit {mean.mean(0).round(3)}  true {y.mean(0).round(3)}  "
              f"MAE M3 {np.abs(mean[:, 2] - y[:, 2]).mean():.3f}  scale s {float(torch.exp(m.bcs_log_s)):.2f}")
