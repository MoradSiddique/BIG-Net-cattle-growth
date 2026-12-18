"""BIG-Net step 1b: simulation pretraining (prior-fitted growth network) for every model
configuration used in the CV. No real data is touched. Cached in outputs/bignet/sim/."""
from __future__ import annotations

import argparse
from dataclasses import replace

from bn_common import Z_ID, Z_STATE, set_threads
from bn_model import ModelCfg
from bn_train import pretrain

CONFIGS = {
    "main": ModelCfg(zs=Z_STATE),
    "z64": ModelCfg(zs=Z_ID + Z_STATE),                   # -SSL and -split encoders give 64-d tokens
    "direct": ModelCfg(zs=Z_STATE, curve=False),
    "nowarp": ModelCfg(zs=Z_STATE, warp=False),
    "nophotos": ModelCfg(zs=Z_STATE, use_views=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    set_threads()
    for c in args.configs:
        print("pretraining", c, flush=True)
        s = pretrain(CONFIGS[c], n=args.n, epochs=args.epochs)
        print(c, "val MAE next visit (kg):", round(s["val_mae_next"], 2), flush=True)


if __name__ == "__main__":
    main()
