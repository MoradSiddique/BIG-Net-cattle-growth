"""Quick check of the fine-tuning stage on cached repeat-0 encoders (several folds pooled).

  python tests/t07_fold_quick.py --pre --views-only --folds 0 1 2 3 4 --origins May
  python tests/t07_fold_quick.py --over "lam_bcs=1.0" ...
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from bn_common import OUT_BN_ENC, OUT_CV  # noqa: E402
from bn_model import ModelCfg  # noqa: E402
from bn_train import SPECS, fit_predict, pretrain  # noqa: E402
from lgs_data import ORIGIN_APR, ORIGIN_MAY, load_wide, repeated_folds, truths  # noqa: E402
from lgs_metrics import summarize  # noqa: E402

ORIG = {"May": ORIGIN_MAY, "April": ORIGIN_APR}


def ref_mae(key, folds):
    out = {}
    for m in ("B1_Mean_gain", "B2s_Shrunk_trend", "B3_Ridge", "LGS_MV"):
        d = pd.read_csv(OUT_CV / f"{key}__kfold__{m}.csv")
        d = d[(d.repeat == 0) & d.fold.isin(folds)]
        out[m] = (np.mean(np.abs(d.pred_adg - d.y_adg)), np.mean(np.abs(d.pred_bcs - d.y_bcs)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--folds", type=int, nargs="*", default=[0])
    ap.add_argument("--origins", nargs="*", default=["May", "April"])
    ap.add_argument("--over", default="")
    ap.add_argument("--views-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(3)
    w = load_wide()
    splits = list(repeated_folds(len(w), 1))
    over = eval(f"dict({args.over})")
    for key in args.origins:
        o = ORIG[key]
        for views in ((True,) if args.views_only else (True, False)):
            cfg = replace(ModelCfg(), use_views=views, **over)
            pre = pretrain(cfg) if args.pre else None
            t = time.time()
            ds = []
            for f in args.folds:
                rep, fold, tr, te = splits[f]
                z = np.load(OUT_BN_ENC / f"r{rep}_f{fold}_full.npz")["z_state"] if views else None
                ws, bs, ex = fit_predict(w, tr, te, z, SPECS[key], cfg, pre, np.random.default_rng(0),
                                        n_members=args.members, steps=args.steps, lr=args.lr, seed=fold)
                ds.append(summarize(ws, bs, truths(w, o).iloc[te].reset_index(drop=True)).assign(lam=ex["lam"], lam_b=ex["lam_bcs"]))
            d = pd.concat(ds)
            print(f"{key:6s} views={views!s:5s} MAE_ADG {np.mean(np.abs(d.pred_adg - d.y_adg)):.4f} "
                  f"MAE_BCS {np.mean(np.abs(d.pred_bcs - d.y_bcs)):.3f} cov80 {d.cov80_adg.mean():.2f} "
                  f"cov95 {d.cov95_adg.mean():.2f} biasADG {np.mean(d.pred_adg - d.y_adg):+.3f} "
                  f"biasBCS {np.mean(d.pred_bcs - d.y_bcs):+.3f} lam {d.lam.mean():.2f} lamB {d.lam_b.mean():.2f}  "
                  f"{time.time() - t:.0f}s", flush=True)
        print("   reference (MAE_ADG, MAE_BCS):",
              {k: (round(a, 4), round(b, 3)) for k, (a, b) in ref_mae(key, args.folds).items()})


if __name__ == "__main__":
    main()
