"""BIG-Net step 4: tables and statistics.

Combines the saved LGS-MV / baseline CV predictions (outputs/cv, untouched) with the BIG-Net
runs (outputs/bignet/cv). All methods share identical animal-level splits (same seeds), so
comparisons are paired animal by animal.

Tables (outputs/bignet/tables)
  BN1_main_<origin>    MAE/RMSE/R2 on weight and ADG, MASE + skill vs mean gain, CRPS, 80/95 %
                       coverage, AUROC/AUPRC/Brier for P(ADG < 0.25), mean +- SD over repeats,
                       animal-level bootstrap 95 % CIs, R2 relative to the noise ceiling
  BN2_tests_<origin>   BIG-Net vs every method: paired Diebold-Mariano (HLN, squared error and CRPS),
                       TOST equivalence with the margins fixed in config.py before any model was run,
                       Holm-adjusted within each family
  BN3_ablation         ablations vs BIG-Net (May origin, shared repeats)
  BN4_transfer         train Apr->May, test May->Jun vs the May-origin model
  BN5_data_efficiency  20 / 40 / 60 / 78 training animals
  BN6_representation   re-ID top-1 and BCS linear-probe R2 of the encoders (test animals per fold)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import bn_common  # noqa: F401
from bn_common import OUT_BN_CV, OUT_BN_LOG, OUT_BN_TAB
from config import OUT_CV, TOST_MARGIN_ADG, TOST_MARGIN_BCS, TOST_MARGIN_W
from lgs_data import load_wide
from lgs_metrics import dm_test, point_metrics, tost
from s06_evaluate import avg_over_repeats, boot_cis, boot_cis_repeat, ceiling, fmt, holm, pval

PROPOSED = "BIG-Net"
KEY = ["MAE_W", "RMSE_W", "R2_W", "MAE_ADG", "RMSE_ADG", "R2_Delta", "CeilingRel_R2", "MASE_ADG", "Skill_MSE_ADG",
       "MAE_BCS", "CRPS_ADG", "CRPS_W", "Cov80_ADG", "Cov95_ADG", "Cov80_W", "Cov95_W", "AUROC", "AUPRC", "Brier",
       "Spearman_ADG"]


def load(folder, scheme="kfold"):
    files = sorted(f for f in folder.glob(f"*__{scheme}__*.csv") if not f.name.endswith(".partial.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f, dtype={"animal_id": str}) for f in files], ignore_index=True)


def save(df, name, caption=""):
    df.to_csv(OUT_BN_TAB / f"{name}.csv", index=False)
    with open(OUT_BN_TAB / f"{name}.md", "w", encoding="utf8") as fh:
        fh.write(f"**{name}.** {caption}\n\n")
        try:
            fh.write(df.to_markdown(index=False))
        except ImportError:
            fh.write(df.to_string(index=False))
        fh.write("\n")


def per_repeat_metrics(dm, ref, r2max):
    out = []
    for rep, g in dm.groupby("repeat"):
        rg = ref[ref.repeat == rep] if ref is not None else None
        kw = {}
        if rg is not None and len(rg):
            kw = dict(ref_mae_adg=np.mean(np.abs(rg.pred_adg - rg.y_adg)), ref_mse_adg=np.mean((rg.pred_adg - rg.y_adg) ** 2))
        out.append(point_metrics(g.reset_index(drop=True), r2max=r2max, **kw))
    return pd.DataFrame(out)


def main_table(cv, origin, r2max):
    sub = cv[cv.origin == origin]
    ref = sub[sub.method == "B1 Mean gain"]
    methods = sorted(sub.method.unique(), key=lambda m: (not m.startswith("BIG-Net"), m))
    methods = [m for m in methods if not m.startswith("A")]          # LGS-MV ablations live elsewhere
    rows = []
    for m in methods:
        dm = sub[sub.method == m]
        if dm.pred_adg.isna().any():
            continue
        pr = per_repeat_metrics(dm, ref, r2max)
        row = {"Method": m, "n_repeats": len(pr)}
        for k in KEY:
            if k in pr:
                row[k], row[k + "_sd"] = pr[k].mean(), pr[k].std(ddof=1) if len(pr) > 1 else np.nan
        cis = {**boot_cis(avg_over_repeats(dm), ["AUROC", "Spearman_ADG"], n_boot=500), **boot_cis_repeat(dm, n_boot=1000)}
        for k, (lo, hi) in cis.items():
            row[k + "_lo"], row[k + "_hi"] = lo, hi
        rows.append(row)
    full = pd.DataFrame(rows)
    tag = origin.split()[0]
    full.to_csv(OUT_BN_TAB / f"BN1_main_{tag}_full.csv", index=False)
    g = lambda r, k: getattr(r, k, np.nan)  # noqa: E731
    show = pd.DataFrame({
        "Method": full.Method, "Reps": full.n_repeats,
        "MAE W (kg)": [fmt(r.MAE_W, r.MAE_W_sd, nd=2) for r in full.itertuples()],
        "MAE ADG [95% CI]": [fmt(r.MAE_ADG, None, r.MAE_ADG_lo, r.MAE_ADG_hi, nd=4) for r in full.itertuples()],
        "R²Δ [95% CI]": [fmt(r.R2_Delta, None, r.R2_Delta_lo, r.R2_Delta_hi) for r in full.itertuples()],
        "R²Δ/R²max": [fmt(g(r, "CeilingRel_R2"), nd=2) for r in full.itertuples()],
        "MASE": [fmt(g(r, "MASE_ADG"), nd=3) for r in full.itertuples()],
        "Skill vs B1": [fmt(g(r, "Skill_MSE_ADG"), nd=3) for r in full.itertuples()],
        "MAE BCS": [fmt(r.MAE_BCS, nd=3) for r in full.itertuples()],
        "CRPS ADG": [fmt(r.CRPS_ADG, nd=4) for r in full.itertuples()],
        "Cov 80/95 ADG": [f"{r.Cov80_ADG:.2f}/{r.Cov95_ADG:.2f}" for r in full.itertuples()],
        "AUROC": [fmt(g(r, "AUROC"), nd=2) for r in full.itertuples()],
        "AUPRC": [fmt(g(r, "AUPRC"), nd=2) for r in full.itertuples()],
        "Brier": [fmt(g(r, "Brier"), nd=3) for r in full.itertuples()],
    })
    save(show, f"BN1_main_{tag}", f"Origin {origin}. Animal-level 5-fold CV; mean ± SD over repeats; 95 % CI from "
         f"an animal-level bootstrap; R²max = {r2max:.3f} (noise ceiling, LGS-MV Table T1).")
    return full


def tests_table(cv, origin, name="BN2_tests"):
    sub = cv[cv.origin == origin]
    if PROPOSED not in sub.method.unique():
        return None
    reps_p = set(sub[sub.method == PROPOSED].repeat.unique())
    rows = []
    for m in sorted(sub.method.unique()):
        if m == PROPOSED or m.startswith("A"):
            continue
        dm_ = sub[sub.method == m]
        reps = sorted(reps_p & set(dm_.repeat.unique()))
        if not reps or dm_.pred_adg.isna().any():
            continue
        ref = avg_over_repeats(sub[(sub.method == PROPOSED) & sub.repeat.isin(reps)]).set_index("animal_id")
        oth = avg_over_repeats(dm_[dm_.repeat.isin(reps)]).set_index("animal_id").loc[ref.index]
        row = {"Comparison": f"BIG-Net vs {m}", "shared_repeats": len(reps)}
        for tgt, margin in (("adg", TOST_MARGIN_ADG), ("w", TOST_MARGIN_W), ("bcs", TOST_MARGIN_BCS)):
            e_a = (ref[f"pred_{tgt}"] - ref[f"y_{tgt}"]).values
            e_b = (oth[f"pred_{tgt}"] - oth[f"y_{tgt}"]).values
            row[f"DM_{tgt}"], row[f"p_DM_{tgt}"] = dm_test(e_a ** 2, e_b ** 2)
            row[f"dMAE_{tgt}"], row[f"p_TOST_{tgt}"], _ = tost(np.abs(e_a), np.abs(e_b), margin)
        row["DM_crps"], row["p_DM_crps"] = dm_test(ref.crps_adg.values, oth.crps_adg.values)
        rows.append(row)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    for c in [c for c in t.columns if c.startswith("p_DM")]:
        t[c + "_holm"] = holm(t[c].values)
    tag = origin.split()[0]
    t.to_csv(OUT_BN_TAB / f"{name}_{tag}_full.csv", index=False)
    show = pd.DataFrame({
        "Comparison": t.Comparison, "Reps": t.shared_repeats,
        "ΔMAE ADG": t.dMAE_adg.map(lambda v: f"{v:+.4f}"), "DM ADG": t.DM_adg.map(lambda v: f"{v:+.2f}"),
        "p (Holm)": t.p_DM_adg_holm.map(pval), "p TOST ADG": t.p_TOST_adg.map(pval),
        "ΔMAE W": t.dMAE_w.map(lambda v: f"{v:+.3f}"), "p W (Holm)": t.p_DM_w_holm.map(pval),
        "p TOST W": t.p_TOST_w.map(pval),
        "ΔMAE BCS": t.dMAE_bcs.map(lambda v: f"{v:+.3f}"), "p BCS (Holm)": t.p_DM_bcs_holm.map(pval),
        "p CRPS (Holm)": t.p_DM_crps_holm.map(pval)})
    save(show, f"{name}_{tag}", f"Origin {origin}. Paired Diebold–Mariano (HLN; negative = BIG-Net better) and "
         f"TOST (margins {TOST_MARGIN_ADG} kg/d, {TOST_MARGIN_W} kg, {TOST_MARGIN_BCS} BCS; fixed in advance) on "
         f"per-animal errors averaged over the shared repeats; Holm-adjusted within each family.")
    return t


def ablation_table(bn, origin):
    sub = bn[(bn.origin == origin) & bn.method.str.startswith("BIG-Net") & ~bn.method.str.contains(r"\(n=")]
    if PROPOSED not in sub.method.unique():
        return None
    reps = set(sub[sub.method == PROPOSED].repeat.unique())
    rows = []
    for m in sorted(sub.method.unique(), key=lambda x: (x != PROPOSED, x)):
        d = sub[sub.method == m]
        r = sorted(reps & set(d.repeat.unique()))
        d = d[d.repeat.isin(r)]
        base = avg_over_repeats(sub[(sub.method == PROPOSED) & sub.repeat.isin(r)]).set_index("animal_id")
        pm = pd.DataFrame([point_metrics(g.reset_index(drop=True)) for _, g in d.groupby("repeat")]).mean()
        a = avg_over_repeats(d).set_index("animal_id").loc[base.index]
        _, p = dm_test(((a.pred_adg - a.y_adg) ** 2).values, ((base.pred_adg - base.y_adg) ** 2).values)
        _, pb = dm_test(((a.pred_bcs - a.y_bcs) ** 2).values, ((base.pred_bcs - base.y_bcs) ** 2).values)
        rows.append({"Variant": m, "Reps": len(r), "MAE W": f"{pm.MAE_W:.2f}", "MAE ADG": f"{pm.MAE_ADG:.4f}",
                     "R²Δ": f"{pm.R2_Delta:.3f}", "MAE BCS": f"{pm.MAE_BCS:.3f}", "CRPS ADG": f"{pm.CRPS_ADG:.4f}",
                     "Cov80/95 ADG": f"{pm.Cov80_ADG:.2f}/{pm.Cov95_ADG:.2f}",
                     "p DM ADG vs BIG-Net": "--" if m == PROPOSED else pval(p),
                     "p DM BCS vs BIG-Net": "--" if m == PROPOSED else pval(pb)})
    t = pd.DataFrame(rows)
    save(t, "BN3_ablation", f"BIG-Net ablations, origin {origin}, paired on shared repeats. -SSL: frozen DINOv2; "
         "-split: no identity/state split; -curve: direct-regression transformer; -ODE: no ODE residual; "
         "-sim: no simulation pretraining; -warp: plain Brody curve; -photos: records only.")
    return t


def transfer_table(bn, cv_all):
    tr = bn[bn.origin.str.startswith("Transfer")]
    if tr.empty:
        return None
    may = cv_all[cv_all.origin.str.startswith("May")]
    rows = []
    for label, d in [("BIG-Net, train Apr->May, test May->Jun", tr[tr.method == PROPOSED]),
                     ("BIG-Net, trained May origin", may[may.method == PROPOSED]),
                     ("B1 Mean gain (May origin)", may[may.method == "B1 Mean gain"]),
                     ("B2 Linear trend (May origin)", may[may.method == "B2 Linear trend"])]:
        if d.empty:
            continue
        pm = pd.DataFrame([point_metrics(g.reset_index(drop=True)) for _, g in d.groupby("repeat")]).mean()
        rows.append({"Setting": label, "Reps": d.repeat.nunique(), "MAE W": f"{pm.MAE_W:.2f}",
                     "MAE ADG": f"{pm.MAE_ADG:.4f}", "R²Δ": f"{pm.R2_Delta:.3f}", "CRPS ADG": f"{pm.CRPS_ADG:.4f}",
                     "Cov80/95 ADG": f"{pm.Cov80_ADG:.2f}/{pm.Cov95_ADG:.2f}"})
    t = pd.DataFrame(rows)
    save(t, "BN4_transfer", "Any-horizon transfer: trained on April->May growth only (no June data of any animal), "
         "evaluated on May->June of the held-out animals.")
    return t


def data_eff_table(bn):
    sub = bn[bn.origin.str.startswith("May") & bn.method.str.startswith(PROPOSED)]
    rows = []
    for m in sorted(sub.method.unique()):
        if m != PROPOSED and "(n=" not in m:
            continue
        n = int(m.split("n=")[1].rstrip(")")) if "(n=" in m else 78
        d = sub[sub.method == m]
        pr = pd.DataFrame([point_metrics(g.reset_index(drop=True)) for _, g in d.groupby("repeat")])
        rows.append({"n_train": n, "Reps": len(pr), "MAE ADG": pr.MAE_ADG.mean(), "MAE ADG SD": pr.MAE_ADG.std(ddof=1),
                     "MAE W": pr.MAE_W.mean(), "R2_Delta": pr.R2_Delta.mean(), "Cov95_ADG": pr.Cov95_ADG.mean()})
    if not rows:
        return None
    t = pd.DataFrame(rows).sort_values("n_train")
    save(t.round(4), "BN5_data_efficiency", "BIG-Net with 20/40/60 randomly chosen training animals per fold "
         "(encoder, transformer and conformal calibration all refitted on the subset) vs all 78.")
    return t


def representation_table():
    p = OUT_BN_LOG / "encoder_checks.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p).drop_duplicates(["repeat", "fold", "variant"], keep="last")
    g = d.groupby("variant").agg(folds=("fold", "size"), reid_top1=("reid_top1", "mean"),
                                 reid_top1_sd=("reid_top1", "std"), reid_allviews=("reid_top1_allviews", "mean"),
                                 chance=("reid_chance", "mean"), bcs_probe_r2=("bcs_probe_r2", "mean"),
                                 bcs_probe_r2_sd=("bcs_probe_r2", "std")).reset_index()
    save(g.round(3), "BN6_representation", "Encoder checks on the test animals of each fold: re-identification "
         "(visit-2 photo retrieves the same animal's visit-1 photo, same view; all-views = concatenated) and "
         "linear-probe R² of BCS from view-averaged z_state.")
    return g


def main():
    w = load_wide()
    ceil = ceiling(w, n_boot=500)
    lgs, bn = load(OUT_CV), load(OUT_BN_CV)
    if bn.empty:
        print("no BIG-Net results yet")
        return
    cv = pd.concat([lgs, bn], ignore_index=True)
    for origin in [o for o in cv.origin.unique() if not o.startswith("Transfer")]:
        if PROPOSED not in cv[cv.origin == origin].method.unique():
            continue
        r2max = ceil["R2max_2month"] if origin.startswith("Apr2m") else ceil["R2max"]
        main_table(cv[~cv.method.str.contains(r"\(n=")], origin, r2max)
        tests_table(cv[~cv.method.str.contains(r"\(n=") & ~(cv.method.str.startswith("BIG-Net -"))], origin)
    may = [o for o in bn.origin.unique() if o.startswith("May")]
    if may:
        ablation_table(bn, may[0])
    transfer_table(bn, cv)
    data_eff_table(bn)
    representation_table()
    print("tables written to", OUT_BN_TAB)


if __name__ == "__main__":
    main()
