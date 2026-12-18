"""Train (and cache) the full-variant encoders for the 5 folds of repeat 0 (reused by the main run)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bn_common import load_dino, set_threads  # noqa: E402
from bn_encoder import TokenStore, fold_features  # noqa: E402
from lgs_data import load_wide, repeated_folds  # noqa: E402

if __name__ == "__main__":
    set_threads()
    w = load_wide()
    store = TokenStore(w.animal_id.tolist())
    dino = load_dino()
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for rep, fold, tr, te in repeated_folds(len(w), reps):
        fold_features(w, tr, te, rep, fold, "full", store=store, dino=dino, steps=60, verbose=True)
