"""MAE of saved LGS-MV-pipeline methods on one fold (repeat 0, fold 0), for smoke comparisons."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bn_common import OUT_CV  # noqa: E402

for o in ("May", "April"):
    for f in sorted(OUT_CV.glob(f"{o}__kfold__*.csv")):
        d = pd.read_csv(f)
        d = d[(d.repeat == 0) & (d.fold == 0)]
        if len(d) and not f.stem.split("__")[2].startswith("A"):
            print(f"{o:6s} {f.stem.split('__')[2]:32s} MAE_ADG {np.mean(np.abs(d.pred_adg - d.y_adg)):.4f}  "
                  f"MAE_BCS {np.mean(np.abs(d.pred_bcs - d.y_bcs)):.3f}  cov80 {d.cov80_adg.mean():.2f}")
