"""Fine-tuning speed vs. thread count (random z_state)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from bn_data import real_batch  # noqa: E402
from bn_model import ModelCfg  # noqa: E402
from bn_train import fit_member  # noqa: E402
from lgs_data import load_wide  # noqa: E402

w = load_wide()
z = np.random.default_rng(0).normal(size=(98, 2, 4, 32)).astype(np.float32)
b = real_batch(w, np.arange(78), z, 2, 3, 3, zs_mu=np.zeros(32, np.float32), zs_sd=np.ones(32, np.float32))
for th in (1, 2, 4, 7):
    torch.set_num_threads(th)
    t = time.time()
    fit_member(ModelCfg(), b, None, 60, 5e-4, 0)
    print(th, "threads", round((time.time() - t) / 60, 4), "s/step")
