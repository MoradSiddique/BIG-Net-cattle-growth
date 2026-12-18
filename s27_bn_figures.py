"""BIG-Net manuscript figures (static PNG, 300 dpi, white background).

Fig1 as-built pipeline schematic        Fig4 ablations (raw and final forecasts)
Fig2 ADG MAE with 95% CI, 3 origins     Fig5 data efficiency and interval coverage
Fig3 shrinkage: raw vs final, lambda    Fig6 Shapley values of input groups
Output: outputs/bignet/figures/manuscript/
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from bn_common import OUT_BN_CV, OUT_BN_FIG, OUT_BN_TAB

OUT = OUT_BN_FIG / "manuscript"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
AQUA, VIOLET = "#00b894", "#6a4ce2"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
ORIGINS = [("May", "May origin: May \u2192 June ADG"), ("April", "April origin: April \u2192 May ADG"),
           ("Apr2m", "Two-month horizon: April \u2192 June ADG")]


def grid(ax, axis="x"):
    ax.grid(axis=axis, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.set_xlim(0, 100), ax.set_ylim(0, 58), ax.axis("off")

    def box(x, y, w, h, title, lines, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc="white", ec=col, lw=1.2))
        ax.add_patch(FancyBboxPatch((x, y + h - 5.2), w, 5.2, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=col, ec=col, lw=1.2))
        ax.text(x + 1.2, y + h - 2.6, title, color="white", fontsize=6.6, fontweight="bold", va="center")
        for i, s in enumerate(lines):
            ax.text(x + 1.2, y + h - 8.0 - i * 2.85, s, color=INK, fontsize=5.4, va="center")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))

    top = 25
    box(0.5, top, 18.5, 31, "1  Inputs (to May)", [
        "Static: sex, breed fractions,", "  birth weight", "Records: birth, April, May", "  weight, lengths, BCS, age",
        "Photos: April, May", "  4 views, Mask R-CNN crop", "June: targets only"], "#2e6e9e")
    box(20.5, top, 19.5, 31, "2  Photo encoder", [
        "DINOv2 ViT-S/14, blocks 0\u20137", "  frozen and cached", "LoRA r = 8 on blocks 8\u201311", "z = [z_id (32) | z_state (32)]",
        "SupCon: cross-view,", "  cross-time; order head;", "  weak weight label", "HSIC(z_id, z_state)"], "#3a8a6e")
    box(41.5, top, 18.5, 31, "3  Transformer", [
        "Tokens: CLS, static,", "  3 record + 8 view tokens", "Fourier age embedding", "2 layers, 4 heads, d = 64",
        "records \u2194 views", "  cross-attention", "134k parameters"], "#b5562f")
    box(61.5, top, 19, 31, "4  Growth head", [
        "Time-warped Brody curve", "  through birth weight", "Anchored at last weighing", "Student-t (\u03bd = 4) fit",
        "ODE residual, ADG in", "  [\u22120.2, 1.5] kg/d", "Ordinal BCS head"], "#a13c3c")
    box(82, top, 17.5, 31, "5  Outputs", [
        "5-member ensemble", "  (inner folds)", "OOB shrinkage \u03bb", "  toward herd-mean gain", "Conformal predictive",
        "  distribution", "June W, ADG, BCS, risk"], "#7a4fa0")
    for x0, x1 in [(19.3, 20.2), (40.3, 41.2), (60.3, 61.2), (80.8, 81.7)]:
        arrow(x0, top + 15, x1, top + 15)
    box(36.5, 2, 37, 18.5, "Simulation pretraining", [
        "100,000 synthetic calves: warped-time Brody growth,",
        "OU deviations, 2\u20134% weighing CV, BCS from condition,",
        "random-projection visual tokens; 8 epochs, then fine-tune"], "#2f8585")
    arrow(55, 21.2, 55, 24.6)
    box(0.5, 2, 34.5, 18.5, "Validation", [
        "Animal-level 5-fold CV \u00d7 10 (LGS-MV splits);",
        "every fitted step inside training folds;",
        "origins May, April, Apr\u2192Jun; transfer"], "#8a6d1f")
    box(75, 2, 24.5, 18.5, "Evaluation", [
        "MAE, R\u00b2\u0394, CRPS, coverage", "DM (HLN), TOST, Holm", "Ablations, n = 20\u201378", "Shapley, saliency"], "#4a5a6a")
    fig.savefig(OUT / "Fig1_bignet_pipeline.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
SHOW = ["BIG-Net", "B1 Mean gain", "B2s Shrunk trend", "B9 Group mean (EB)", "B3 Ridge", "B3 SVR", "B3 RF",
        "E6 Stacked ensemble (nested CV)", "B6 CNN fusion", "M7 MobileNet fusion", "LGS-MV", "N1 LSTM", "N2 GRU"]
LABEL = {"E6 Stacked ensemble (nested CV)": "E6 Stacked ensemble", "B9 Group mean (EB)": "B9 Group mean"}


def fig2():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
    for ax, (o, title) in zip(axes, ORIGINS):
        t = pd.read_csv(OUT_BN_TAB / f"BN1_main_{o}_full.csv").set_index("Method")
        meths = [m for m in SHOW if m in t.index]
        for i, m in enumerate(meths):
            y = len(SHOW) - 1 - SHOW.index(m)
            col = BLUE if m == "BIG-Net" else ORANGE if m.startswith("B1") else GRAY
            r = t.loc[m]
            ax.plot([r.MAE_ADG_lo, r.MAE_ADG_hi], [y, y], color=col, lw=1.4, solid_capstyle="round")
            ax.plot(r.MAE_ADG, y, "o", ms=5, color=col, mec="white", mew=0.8)
        b1 = t.loc["B1 Mean gain", "MAE_ADG"]
        ax.axvline(b1, color=ORANGE, lw=0.8, ls=(0, (3, 2)))
        ax.set_title(title, fontsize=8.2, loc="left")
        ax.set_xlabel("MAE of ADG (kg/d), 95% CI")
        grid(ax)
    axes[0].set_yticks(range(len(SHOW)))
    axes[0].set_yticklabels([LABEL.get(m, m) for m in SHOW[::-1]], fontsize=7.5)
    for lab in axes[0].get_yticklabels():
        if lab.get_text() == "BIG-Net":
            lab.set_color(BLUE), lab.set_fontweight("bold")
        if lab.get_text().startswith("B1"):
            lab.set_color(ORANGE), lab.set_fontweight("bold")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "Fig2_main_accuracy.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
def fig3():
    st = pd.read_csv(OUT_BN_TAB / "BN9_manuscript_stats.csv").set_index("origin")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.1, 1]))
    names = ["May", "April", "Apr2m", "Transfer"]
    lab = ["May", "April", "Apr\u2192Jun", "Transfer"]
    b1 = {"May": 0.1164, "April": 0.0893, "Apr2m": 0.0780, "Transfer": 0.1164}
    x = np.arange(len(names))
    a.plot(x, [st.loc[n, "mae_model"] for n in names], "o", color=VIOLET, ms=6, mec="white", label="Raw network (before shrinkage)")
    a.plot(x, [st.loc[n, "mae_final"] for n in names], "o", color=BLUE, ms=6, mec="white", label="BIG-Net (after shrinkage)")
    a.plot(x, [b1[n] for n in names], "_", color=ORANGE, ms=16, mew=2, label="B1 mean gain")
    a.set_xticks(x, lab)
    a.set_ylabel("MAE of ADG (kg/d)")
    a.set_ylim(0.06, 0.15)
    a.legend(frameon=False, fontsize=7, loc="lower left")
    a.set_title("(a) Accuracy before and after shrinkage", loc="left", fontsize=8.5)
    grid(a, "y")
    rng = np.random.default_rng(0)
    for i, n in enumerate(names[:3]):
        f = pd.read_csv(OUT_BN_CV / f"{n}__kfold__BIG_Net.csv").groupby(["repeat", "fold"]).lam.first().values
        b.scatter(i + rng.uniform(-0.18, 0.18, len(f)), f, s=10, color=BLUE, alpha=0.55, lw=0)
        b.plot([i - 0.28, i + 0.28], [f.mean()] * 2, color=INK, lw=1.4)
        b.text(i + 0.3, f.mean(), f"{f.mean():.2f}", fontsize=7, va="center", color=INK)
    b.set_xticks(range(3), lab[:3])
    b.set_ylabel("Out-of-bag shrinkage \u03bb (per fold)")
    b.set_ylim(-0.03, 0.5)
    b.set_title("(b) Weight given to the network's own signal", loc="left", fontsize=8.5)
    grid(b, "y")
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "Fig3_shrinkage.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
def fig4():
    ab = pd.read_csv(OUT_BN_TAB / "BN10_ablation_raw.csv")
    ab = ab[~ab.variant.str.contains("_n_")]
    names = {"BIG_Net": "BIG-Net (full)", "BIG_Net_photos": "\u2212photos", "BIG_Net_curve": "\u2212curve head (direct)",
             "BIG_Net_ODE": "\u2212ODE residual", "BIG_Net_sim": "\u2212simulation pretraining",
             "BIG_Net_warp": "\u2212time warp (plain Brody)", "BIG_Net_SSL": "\u2212SSL (frozen DINOv2)",
             "BIG_Net_split": "\u2212identity/state split"}
    ab = ab.set_index("variant").loc[list(names)]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    y = np.arange(len(ab))[::-1]
    for yy, (v, r) in zip(y, ab.iterrows()):
        ax.plot([min(r.mae_final, r.mae_model), max(r.mae_final, r.mae_model)], [yy, yy], color="#dddddd", lw=1.2)
        ax.plot(min(r.mae_model, 0.155), yy, ">" if r.mae_model > 0.155 else "o", color=VIOLET, ms=6, mec="white")
        if r.mae_model > 0.155:
            ax.text(0.1535, yy + 0.32, f"{r.mae_model:.3f}", fontsize=6.5, color=VIOLET, ha="right")
        ax.plot(r.mae_final, yy, "o", color=BLUE, ms=6, mec="white")
    ax.axvline(0.1164, color=ORANGE, lw=0.8, ls=(0, (3, 2)))
    ax.text(0.1166, len(ab) - 0.45, "B1", color=ORANGE, fontsize=7)
    ax.set_yticks(y, [names[v] for v in ab.index], fontsize=7.5)
    ax.set_xlim(0.105, 0.156)
    ax.set_xlabel("MAE of ADG, May origin (kg/d), repeats 0\u20131")
    ax.plot([], [], "o", color=VIOLET, label="Raw network"), ax.plot([], [], "o", color=BLUE, label="After shrinkage")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    grid(ax)
    fig.savefig(OUT / "Fig4_ablations.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
def fig5():
    ab = pd.read_csv(OUT_BN_TAB / "BN10_ablation_raw.csv").set_index("variant")   # paired repeats 0-1
    de = pd.DataFrame({"n_train": [20, 40, 60, 78], "MAE ADG": [ab.loc[v, "mae_final"] for v in
                       ["BIG_Net_n_20", "BIG_Net_n_40", "BIG_Net_n_60", "BIG_Net"]]})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a.plot(de.n_train, de["MAE ADG"], "-o", color=BLUE, lw=2, ms=6, mec="white")
    a.axhline(0.1164, color=ORANGE, lw=0.8, ls=(0, (3, 2)))
    a.text(21, 0.1172, "B1 mean gain, 78 animals", color=ORANGE, fontsize=7)
    a.set_xticks([20, 40, 60, 78])
    a.set_xlabel("Training animals per fold")
    a.set_ylabel("MAE of ADG, May origin (kg/d)\nrepeats 0\u20131")
    a.set_title("(a) Data efficiency", loc="left", fontsize=8.5)
    grid(a, "y")
    rows = []
    for o, l in [("May", "May"), ("April", "April"), ("Apr2m", "Apr\u2192Jun")]:
        t = pd.read_csv(OUT_BN_TAB / f"BN1_main_{o}_full.csv").set_index("Method").loc["BIG-Net"]
        rows.append((l, t.Cov80_ADG, t.Cov95_ADG))
    tr = pd.read_csv(OUT_BN_CV / "Transfer__kfold__BIG_Net.csv")
    rows.append(("Transfer", tr.cov80_adg.mean(), tr.cov95_adg.mean()))
    x = np.arange(len(rows))
    b.bar(x - 0.19, [r[1] for r in rows], 0.36, color=AQUA, label="80% interval")
    b.bar(x + 0.19, [r[2] for r in rows], 0.36, color=BLUE, label="95% interval")
    for xx, r in zip(x, rows):
        b.text(xx - 0.19, r[1] + 0.01, f"{r[1]:.2f}", ha="center", fontsize=6.5, color=INK)
        b.text(xx + 0.19, r[2] + 0.01, f"{r[2]:.2f}", ha="center", fontsize=6.5, color=INK)
    b.axhline(0.8, color=AQUA, lw=0.8, ls=(0, (3, 2))), b.axhline(0.95, color=BLUE, lw=0.8, ls=(0, (3, 2)))
    b.set_xticks(x, [r[0] for r in rows])
    b.set_ylim(0.6, 1.1)
    b.set_ylabel("Empirical coverage of ADG")
    b.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
    b.set_title("(b) Interval coverage", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "Fig5_data_efficiency_coverage.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------
def fig6():
    s = pd.read_csv(OUT_BN_TAB / "BN7_shapley.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    cols = [VIOLET if "photos" in g else BLUE for g in s.group]
    ax.barh(s.group, s.mean_abs_shapley_kg_d, color=cols, height=0.62)
    for i, v in enumerate(s.mean_abs_shapley_kg_d):
        ax.text(v + 0.0015, i, f"{v:.3f}", va="center", fontsize=7, color=INK)
    ax.set_xlabel("Mean |Shapley value| on the ADG forecast (kg/d)")
    ax.set_xlim(0, 0.11)
    grid(ax)
    fig.savefig(OUT / "Fig6_shapley.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
    print("figures in", OUT)
