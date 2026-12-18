"""Encoder smoke test: parameter count, step time, embeddings and checks on one fold."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from bn_common import load_dino, set_threads  # noqa: E402
from bn_encoder import Encoder, TokenStore, embed_all, representation_checks, train_encoder  # noqa: E402
from lgs_data import load_wide, repeated_folds  # noqa: E402

set_threads()
w = load_wide()
store = TokenStore(w.animal_id.tolist())
dino = load_dino()
enc = Encoder(dino)
lora, heads = enc.n_params()
total = sum(p.numel() for p in dino.parameters())
print(f"LoRA params {lora} ({100 * lora / total:.2f}% of ViT-S {total}), head params {heads}")
_, _, tr, te = next(repeated_folds(len(w), 1))
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6
t = time.time()
enc, hist = train_encoder(store, w, tr, steps=steps, dino=dino, verbose=True)
print(f"{(time.time() - t) / steps:.2f} s/step")
t = time.time()
z_id, z_st = embed_all(enc, store)
print(f"embed all {time.time() - t:.1f}s", z_id.shape, z_st.shape)
print(representation_checks(z_id, z_st, w, tr, te))
