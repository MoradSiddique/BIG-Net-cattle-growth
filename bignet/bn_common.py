"""Shared paths, constants and helpers for BIG-Net (proposed study 2).

BIG-Net re-uses the LGS-MV pipeline in ``Code/code`` for data access, fold generation
(identical seeds -> identical animal-level splits), predictive summaries and statistics,
so every BIG-Net result is paired with the saved LGS-MV / baseline results animal by animal.

Leakage rules (enforced in the loaders and asserted in the runners)
  * Visit-3 (June) photos are never read.
  * Visit-3 records are read only as training targets for training-fold animals, and as
    truths for scoring test animals.
  * Everything fitted from data (SSL encoder, LoRA, scalers, transformer, conformal
    calibration) is fitted on the training animals of the fold only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

BN_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BN_DIR.parent                      # .../Time Series/Code
LGS_DIR = PROJECT_DIR / "code"
if str(LGS_DIR) not in sys.path:
    sys.path.insert(0, str(LGS_DIR))
os.environ.setdefault("TORCH_HOME", str(PROJECT_DIR / ".cache" / "torch"))

from config import OUT, OUT_CV, OUT_DATA, OUT_FEAT, SEED, VIEWS  # noqa: E402

OUT_BN = OUT / "bignet"
OUT_BN_TOK = OUT_BN / "tokens"
OUT_BN_ENC = OUT_BN / "encoders"          # per-fold SSL encoders and their z features
OUT_BN_CV = OUT_BN / "cv"                 # per-method CV predictions (same format as outputs/cv)
OUT_BN_SIM = OUT_BN / "sim"
OUT_BN_TAB = OUT_BN / "tables"
OUT_BN_FIG = OUT_BN / "figures"
OUT_BN_LOG = OUT_BN / "logs"
for _d in (OUT_BN, OUT_BN_TOK, OUT_BN_ENC, OUT_BN_CV, OUT_BN_SIM, OUT_BN_TAB, OUT_BN_FIG, OUT_BN_LOG):
    _d.mkdir(parents=True, exist_ok=True)

DINO_REPO = PROJECT_DIR / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
MASK_DIR = OUT_FEAT / "masks"
PHOTO_VISITS = (1, 2)              # June photos never enter any model
N_BLOCKS = 12                      # ViT-S/14
LORA_BLOCKS = 4                    # LoRA on the last 4 blocks; frozen tokens cached after block 8
FROZEN_UPTO = N_BLOCKS - LORA_BLOCKS
N_AUG = 4                          # augmented copies per photo in the token cache (+1 clean copy)
Z_ID, Z_STATE = 32, 32             # identity / state embedding sizes

# Fixed (not data-derived) input scales, shared by the simulator and real data.
SCALE = {"w": 100.0, "len": 100.0, "bcs": 5.0, "age": 365.0}
BCS_LEVELS = [1.5 + 0.25 * i for i in range(13)]        # 1.5 ... 4.5
ADG_BOUNDS = (-0.2, 1.5)                                 # kg/day plausibility band


def set_threads():
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))


def load_dino():
    import torch
    m = torch.hub.load(str(DINO_REPO), "dinov2_vits14", source="local", trust_repo=True)
    return m.eval()
