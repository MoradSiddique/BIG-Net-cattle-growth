"""BIG-Net step 3: new baselines (LSTM, GRU, M7 MobileNet fusion, TabPFN v2 if installed) on
the same repeated animal-level folds, using the LGS-MV runner. Results go to
outputs/bignet/cv; the existing LGS-MV baselines in outputs/cv are reused, not re-run."""
from __future__ import annotations

import argparse

import bn_common  # noqa: F401  (sets sys.path)
import s03_cv
from bn_baselines import NEW_BASELINES
from bn_common import OUT_BN_CV, OUT_BN_LOG
from lgs_data import ORIGIN_APR, ORIGIN_APR2, ORIGIN_MAY, load_wide

s03_cv.OUT_CV = OUT_BN_CV          # write to the BIG-Net folder, never to outputs/cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--origins", nargs="*", default=["May", "April", "Apr2m"])
    ap.add_argument("--methods", nargs="*", default=None)
    args = ap.parse_args()
    w = load_wide()
    log = open(OUT_BN_LOG / "baselines_log.txt", "a", encoding="utf8")
    for o in (ORIGIN_MAY, ORIGIN_APR, ORIGIN_APR2):
        if o.name.split()[0] not in args.origins:
            continue
        for name, fn in NEW_BASELINES.items():
            if args.methods is None or name in args.methods:
                s03_cv.run_method(name, fn, w, None, o, args.repeats, log=log)
    log.close()


if __name__ == "__main__":
    main()
