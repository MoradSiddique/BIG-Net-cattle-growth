"""BIG-Net step 2: animal-level repeated 5-fold CV (same splits as LGS-MV), ablations,
temporal transfer and data-efficiency runs. Resumable: per-fold partial files.

Examples (from Code/bignet):
  python s21_bn_cv.py --methods BIG-Net --origins May April Apr2m Transfer --repeats 10
  python s21_bn_cv.py --methods "BIG-Net -SSL" "BIG-Net -split" "BIG-Net -curve" "BIG-Net -ODE" \
                      "BIG-Net -sim" "BIG-Net -warp" "BIG-Net -photos" --origins May --repeats 2
  python s21_bn_cv.py --methods BIG-Net --origins May --repeats 2 --n-train 20 40 60
  python s21_bn_cv.py --smoke          # one fold, few steps, writes to outputs/bignet/smoke
"""
from __future__ import annotations

import argparse
import json
import re
import time
import zlib
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from bn_common import OUT_BN, OUT_BN_CV, OUT_BN_LOG, SEED, Z_ID, Z_STATE, set_threads
from bn_encoder import TokenStore, fold_features
from bn_model import ModelCfg
from bn_train import SPECS, fit_predict, pretrain
from lgs_data import ORIGIN_APR, ORIGIN_APR2, ORIGIN_MAY, load_wide, repeated_folds, truths
from lgs_metrics import summarize

ORIGINS = {"May": ORIGIN_MAY, "April": ORIGIN_APR, "Apr2m": ORIGIN_APR2, "Transfer": ORIGIN_MAY}

# method -> (encoder variant or None, model-config overrides, use simulation pretraining)
METHODS = {
    "BIG-Net": ("full", {}, True),
    "BIG-Net -SSL": ("frozen", {}, True),             # frozen DINOv2 features, no SSL / LoRA
    "BIG-Net -split": ("nosplit", {}, True),          # no identity/state split, no HSIC
    "BIG-Net -curve": ("full", {"curve": False}, True),   # = direct-regression transformer
    "BIG-Net -ODE": ("full", {"lam_ode": 0.0}, True),
    "BIG-Net -sim": ("full", {}, False),              # no simulation pretraining
    "BIG-Net -warp": ("full", {"warp": False}, True), # plain Brody curve exactly as in the design
    "BIG-Net -photos": (None, {"use_views": False}, True),
}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def run(method: str, origin_key: str, w, store, n_repeats: int, enc_steps: int, ft_steps: int, members: int,
        n_train: int | None = None, max_folds: int | None = None, out_dir=OUT_BN_CV, log=None):
    variant, over, use_sim = METHODS[method]
    o = ORIGINS[origin_key]
    spec = SPECS[origin_key]
    name = method if n_train is None else f"{method} (n={n_train})"
    path = out_dir / f"{origin_key}__kfold__{slug(name)}.csv"
    if path.exists():
        print(f"  [cached] {name} / {origin_key}")
        return pd.read_csv(path, dtype={"animal_id": str})
    zs = Z_STATE if variant == "full" else Z_ID + Z_STATE
    cfg = replace(ModelCfg(zs=zs), **over)
    pre = pretrain(cfg) if use_sim else None
    t = truths(w, o)
    part = path.with_suffix(".partial.csv")
    rows, done = [], set()
    if part.exists():
        prev = pd.read_csv(part, dtype={"animal_id": str})
        rows.append(prev)
        done = set(zip(prev["repeat"], prev["fold"]))
    curves = []
    t0 = time.time()
    for k, (rep, fold, tr, te) in enumerate(repeated_folds(len(w), n_repeats)):
        if max_folds is not None and k >= max_folds:
            break
        if (rep, fold) in done:
            continue
        tr_fit = tr
        if n_train is not None and n_train < len(tr):
            tr_fit = np.sort(np.random.default_rng(SEED + 31 * rep + fold).choice(tr, n_train, replace=False))
        z_state, view_ok = None, None
        if variant is not None:
            vkey = variant if n_train is None else f"{variant}_n{n_train}"
            _, z_state = fold_features(w, tr_fit, te, rep, fold, variant, store=store, steps=enc_steps,
                                       verbose=True, cache_key=vkey)
        rng = np.random.default_rng(SEED + 7919 * (zlib.crc32(f"{name}|{rep}".encode()) % 1000) + fold)
        tf = time.time()
        w_s, b_s, ex = fit_predict(w, tr_fit, te, z_state, spec, cfg, pre, rng, n_members=members, steps=ft_steps,
                                   seed=1000 * rep + fold)
        d = summarize(w_s, b_s, t.iloc[te].reset_index(drop=True))
        d.insert(0, "fold", fold)
        d.insert(0, "repeat", rep)
        d["sigma_w"] = ex["sig"]
        d["mu_model"] = ex["mu_model"]
        d["lam"], d["lam_bcs"] = ex["lam"], ex["lam_bcs"]
        if ex["params"] is not None:
            for j, p in enumerate(["A", "k", "r", "gamma"]):
                d[f"curve_{p}"] = ex["params"][:, j]
        rows.append(d)
        d.to_csv(part, mode="a", header=not part.exists(), index=False)
        print(f"    {name} {origin_key} r{rep} f{fold}: MAE_ADG={np.mean(np.abs(d.pred_adg - d.y_adg)):.4f} "
              f"cov80={d.cov80_adg.mean():.2f}  fit {time.time() - tf:.0f}s  total {time.time() - t0:.0f}s",
              flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "method", name)
    out.insert(1, "origin", o.name if origin_key != "Transfer" else "Transfer (train Apr->May, test May->Jun)")
    out.insert(2, "scheme", "kfold")
    if max_folds is None:
        out.to_csv(path, index=False)
        part.unlink(missing_ok=True)
    msg = f"  {name:28s} {origin_key:9s} {time.time() - t0:7.0f}s  MAE_ADG={np.mean(np.abs(out.pred_adg - out.y_adg)):.4f}"
    print(msg, flush=True)
    if log is not None:
        log.write(msg + "\n")
        log.flush()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=["BIG-Net"])
    ap.add_argument("--origins", nargs="*", default=["May", "April", "Apr2m", "Transfer"])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--n-train", type=int, nargs="*", default=None)
    ap.add_argument("--enc-steps", type=int, default=60)
    ap.add_argument("--ft-steps", type=int, default=200)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    # One process per job: if another copy of run_bignet.ps1 is already doing this exact job, skip it.
    import hashlib, msvcrt, sys
    key = hashlib.md5(" ".join(sys.argv[1:]).encode()).hexdigest()[:10]
    lock_dir = OUT_BN / "logs" / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    global _LOCK_FH
    _LOCK_FH = open(lock_dir / f"s21_{key}.lock", "a+")
    try:
        msvcrt.locking(_LOCK_FH.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print(f"another process is already running this job ({' '.join(sys.argv[1:])}); skipping")
        return
    set_threads()
    w = load_wide()
    store = TokenStore(w.animal_id.tolist())
    log = open(OUT_BN_LOG / "cv_log.txt", "a", encoding="utf8")
    log.write(f"# {time.ctime()} {json.dumps(vars(args))}\n")
    if args.smoke:
        sd = OUT_BN / "smoke"
        sd.mkdir(exist_ok=True)
        for m in args.methods:
            for o in args.origins:
                run(m, o, w, store, 1, enc_steps=args.enc_steps, ft_steps=args.ft_steps, members=args.members,
                    max_folds=1, out_dir=sd, log=log)
        return
    for m in args.methods:
        for o in args.origins:
            for n in (args.n_train or [None]):
                run(m, o, w, store, args.repeats, args.enc_steps, args.ft_steps, args.members, n_train=n, log=log)
    log.close()


if __name__ == "__main__":
    main()
