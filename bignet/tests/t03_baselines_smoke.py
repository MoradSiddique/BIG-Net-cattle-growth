"""Smoke test for the new baselines on one fold of the May origin."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from bn_baselines import NEW_BASELINES  # noqa: E402
from lgs_data import ORIGIN_APR, ORIGIN_MAY, load_wide, repeated_folds, truths  # noqa: E402
from lgs_metrics import summarize  # noqa: E402

w = load_wide()
_, _, tr, te = next(repeated_folds(len(w), 1))
for o in (ORIGIN_MAY, ORIGIN_APR):
    for name, fn in NEW_BASELINES.items():
        t = time.time()
        ws, bs = fn(w, tr, te, o, None, np.random.default_rng(0))
        d = summarize(ws, bs, truths(w, o).iloc[te].reset_index(drop=True))
        print(f"{o.name[:6]} {name:22s} MAE_ADG {np.mean(np.abs(d.pred_adg - d.y_adg)):.4f} "
              f"MAE_BCS {np.mean(np.abs(d.pred_bcs - d.y_bcs)):.3f}  {time.time() - t:.1f}s")
