"""BIG-Net: extra numbers for the manuscript (read-only on CV outputs).

  * out-of-bag shrinkage lambda (ADG and BCS) per origin
  * accuracy of the raw ensemble forecast before shrinkage (mu_model)
  * spread of the forecasts across animals, rank correlation with the outcome
  * fitted growth-curve parameters
  * model size

Output: outputs/bignet/tables/BN9_manuscript_stats.csv (+ printed)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from bn_common import OUT_BN_CV, OUT_BN_TAB
from bn_model import BIGNet, ModelCfg

DAYS = {"May": 31, "April": 30, "Apr2m": 61, "Transfer": 31}


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    rows = []
    for o, d in DAYS.items():
        f = OUT_BN_CV / f"{o}__kfold__BIG_Net.csv"
        x = pd.read_csv(f)
        x["adg_model"] = x.pred_adg + (x.mu_model - x.pred_w) / d
        per_rep = []
        for rep, g in x.groupby("repeat"):
            per_rep.append(dict(
                mae_final=np.mean(np.abs(g.y_adg - g.pred_adg)),
                mae_model=np.mean(np.abs(g.y_adg - g.adg_model)),
                r2_final=r2(g.y_adg.values, g.pred_adg.values),
                r2_model=r2(g.y_adg.values, g.adg_model.values),
                rho_final=spearmanr(g.y_adg, g.pred_adg)[0],
                rho_model=spearmanr(g.y_adg, g.adg_model)[0],
                sd_pred_final=g.pred_adg.std(), sd_pred_model=g.adg_model.std(),
            ))
        pr = pd.DataFrame(per_rep)
        lam = x.groupby(["repeat", "fold"]).lam.first()
        lamb = x.groupby(["repeat", "fold"]).lam_bcs.first()
        row = dict(origin=o, reps=x.repeat.nunique(), folds=len(lam),
                   lam_mean=lam.mean(), lam_sd=lam.std(), lam_min=lam.min(), lam_max=lam.max(),
                   lam_zero_share=(lam < 0.01).mean(),
                   lam_bcs_mean=lamb.mean(), lam_bcs_sd=lamb.std(),
                   sd_obs_adg=x.groupby("repeat").y_adg.std().mean(),
                   curve_A_median=x.curve_A.median(), curve_k_median=x.curve_k.median(),
                   curve_gamma_median=x.curve_gamma.median(),
                   curve_gamma_q10=x.curve_gamma.quantile(0.1), curve_gamma_q90=x.curve_gamma.quantile(0.9))
        for c in pr.columns:
            row[c] = pr[c].mean()
            row[c + "_sd"] = pr[c].std()
        rows.append(row)
    out = pd.DataFrame(rows)
    m = BIGNet(ModelCfg())
    n_par = sum(p.numel() for p in m.parameters())
    out["transformer_params"] = n_par
    out.to_csv(OUT_BN_TAB / "BN9_manuscript_stats.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(out.T.to_string())

    # ablations and data efficiency: raw (pre-shrinkage) and final accuracy on the shared repeats 0-1
    ab = []
    for slug in ["BIG_Net", "BIG_Net_photos", "BIG_Net_curve", "BIG_Net_ODE", "BIG_Net_sim", "BIG_Net_warp",
                 "BIG_Net_SSL", "BIG_Net_split", "BIG_Net_n_20", "BIG_Net_n_40", "BIG_Net_n_60"]:
        x = pd.read_csv(OUT_BN_CV / f"May__kfold__{slug}.csv")
        x = x[x.repeat < 2]
        x["adg_model"] = x.pred_adg + (x.mu_model - x.pred_w) / 31
        e_m = x.groupby("animal_id").apply(lambda g: np.mean(np.abs(g.y_adg - g.adg_model)))
        e_f = x.groupby("animal_id").apply(lambda g: np.mean(np.abs(g.y_adg - g.pred_adg)))
        lam = x.groupby(["repeat", "fold"]).lam.first()
        ab.append(dict(variant=slug, mae_final=e_f.mean(), mae_model=e_m.mean(), lam_mean=lam.mean(),
                       rho_model=spearmanr(x.y_adg, x.adg_model)[0]))
    ab = pd.DataFrame(ab)
    ref = ab.set_index("variant").loc["BIG_Net"]
    ab["d_model_vs_full"] = ab.mae_model - ref.mae_model
    ab.to_csv(OUT_BN_TAB / "BN10_ablation_raw.csv", index=False)
    print(ab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
