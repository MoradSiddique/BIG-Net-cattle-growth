"""Build the BIG-Net manuscript: markdown source (+ supplementary tables from the result CSVs) -> HTML.

The HTML is then opened in MS Word through COM (s28_bn_build_docx.ps1) and saved as .docx and .pdf.
Supported markdown: front-matter title, # / ## headings, paragraphs, '- ' bullets, '1. ' lists, pipe tables,
![](FIG:name.png) figures, **bold**, *italic*, ^sup^, ~sub~.
"""
import html
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "bignet"
TAB, FIG = ROOT / "tables", ROOT / "figures"
MAN = ROOT / "manuscript"
SRC = MAN / "BIG-Net_manuscript_v1_source.md"
OUT = MAN / "BIG-Net_manuscript_v1.html"


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def minus(v):
    v = str(v)
    return re.sub(r"(?<!\w)-(?=\d)", "\u2212", v)


def md_table(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(minus(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main_table(origin):
    t = pd.read_csv(TAB / f"BN1_main_{origin}_full.csv")
    return pd.DataFrame({
        "Method": t.Method, "Reps": t.n_repeats, "MAE W": t.MAE_W.map("{:.2f}".format),
        "MAE ADG [95% CI]": [f"{a:.4f} [{l:.4f}, {h:.4f}]" for a, l, h in zip(t.MAE_ADG, t.MAE_ADG_lo, t.MAE_ADG_hi)],
        "R²Δ": t.R2_Delta.map("{:.3f}".format), "MASE": t.MASE_ADG.map("{:.3f}".format),
        "MAE BCS": t.MAE_BCS.map("{:.3f}".format), "CRPS ADG": t.CRPS_ADG.map("{:.4f}".format),
        "Cov 80/95": [f"{a:.2f}/{b:.2f}" for a, b in zip(t.Cov80_ADG, t.Cov95_ADG)],
        "AUROC": t.AUROC.map("{:.2f}".format), "Brier": t.Brier.map("{:.3f}".format)})


def test_table(origin):
    t = pd.read_csv(TAB / f"BN2_tests_{origin}_full.csv")
    return pd.DataFrame({
        "Comparison": t.Comparison.str.replace("BIG-Net vs ", "vs "), "Reps": t.shared_repeats,
        "ΔMAE ADG": t.dMAE_adg.map("{:+.4f}".format), "p DM ADG (Holm)": t.p_DM_adg_holm.map(fmt_p),
        "p TOST ADG": t.p_TOST_adg.map(fmt_p), "ΔMAE W": t.dMAE_w.map("{:+.2f}".format),
        "ΔMAE BCS": t.dMAE_bcs.map("{:+.3f}".format), "p DM BCS (Holm)": t.p_DM_bcs_holm.map(fmt_p),
        "p TOST BCS": t.p_TOST_bcs.map(fmt_p), "p DM CRPS (Holm)": t.p_DM_crps_holm.map(fmt_p)})


def supplement():
    s = ["# Supplementary material", ""]
    s += ["**Table S1.** All methods at the May origin (forecasting 9 June from records up to 9 May), including the "
          "BIG-Net ablations (2 repeats). Mean over repeats; MAE ADG with animal-bootstrap 95% CI; "
          "Brier: Brier score of P(ADG~23~ < 0.25 kg/d).", "", md_table(main_table("May")), ""]
    names = {"May": "May origin", "April": "April origin (forecasting April–May ADG)",
             "Apr2m": "two-month horizon (April origin, forecasting April–June ADG)"}
    for i, o in enumerate(["May", "April", "Apr2m"], start=2):
        s += [f"**Table S{i}.** Paired tests of BIG-Net against every other method, {names[o]}. ΔMAE < 0: BIG-Net "
              "better. DM: Diebold–Mariano test with HLN correction on squared error, Holm-adjusted. TOST: equivalence "
              "within ±0.01 kg/d (ADG) and ±0.05 (BCS).", "", md_table(test_table(o)), ""]
    b = pd.read_csv(TAB / "BN9_manuscript_stats.csv")
    lab = {"May": "May", "April": "April", "Apr2m": "Apr→Jun", "Transfer": "Transfer"}
    s9 = pd.DataFrame({
        "Origin": b.origin.map(lab), "Folds": b.folds,
        "λ mean (SD)": [f"{m:.3f} ({sd:.3f})" for m, sd in zip(b.lam_mean, b.lam_sd)],
        "λ range": [f"{a:.2f}–{c:.2f}" for a, c in zip(b.lam_min, b.lam_max)],
        "Share λ < 0.01": b.lam_zero_share.map("{:.2f}".format), "λ BCS": b.lam_bcs_mean.map("{:.3f}".format),
        "MAE raw": b.mae_model.map("{:.4f}".format), "MAE final": b.mae_final.map("{:.4f}".format),
        "R²Δ raw": b.r2_model.map("{:.2f}".format), "R²Δ final": b.r2_final.map("{:.3f}".format),
        "Spearman raw": b.rho_model.map("{:.3f}".format),
        "SD forecast raw / final": [f"{a:.3f} / {c:.3f}" for a, c in zip(b.sd_pred_model, b.sd_pred_final)],
        "SD observed": b.sd_obs_adg.map("{:.3f}".format),
        "γ median [10–90%]": [f"{g:.2f} [{l:.2f}, {h:.2f}]" for g, l, h in
                              zip(b.curve_gamma_median, b.curve_gamma_q10, b.curve_gamma_q90)],
        "A median (kg)": b.curve_A_median.map("{:.0f}".format)})
    s += ["**Table S5.** Out-of-bag shrinkage and the raw network. λ: weight on the network's own forecast increment "
          "(0 = herd-mean gain, 1 = raw network), per outer fold. Raw: ensemble forecast before shrinkage; final: "
          "BIG-Net. SD forecast: between-animal SD of the ADG forecasts (kg/d). γ, A: fitted curve parameters of test "
          "animals. Transfer: trained on April→May growth, tested on May→June.", "", md_table(s9), ""]
    tr = pd.read_csv(TAB / "BN4_transfer.csv")
    tr["Setting"] = tr.Setting.str.replace("->", "→")
    s += ["**Table S6.** Transfer: BIG-Net trained on April→May growth only (no June data) and tested on May→June "
          "growth of held-out animals, against the May-trained model and two baselines.", "", md_table(tr), ""]
    sh = pd.read_csv(TAB / "BN7_shapley.csv")
    sh = pd.DataFrame({"Input group": sh.group.str.replace("M1", "April").str.replace("M2", "May"),
                       "Mean |Shapley| (kg/d)": sh.mean_abs_shapley_kg_d.map("{:.4f}".format)})
    s += ["**Table S7.** Mean absolute Monte-Carlo Shapley values (200 permutations) of seven input groups for the raw "
          "ADG forecast of one ensemble member, repeat 0, fold 0, May origin (20 test animals).", "", md_table(sh), ""]
    for o, n in [("April", "S8a"), ("Apr2m", "S8b")]:
        t = main_table(o)
        t = t[~t.Method.str.contains("BIG-Net -")]
        s += [f"**Table {n}.** All methods, {names[o]}.", "", md_table(t), ""]
    return "\n".join(s)


def inline(t):
    t = html.escape(t.replace("\\*", "&ast;"), quote=False).replace("&amp;ast;", "*")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"\^(.+?)\^", r"<sup>\1</sup>", t)
    t = re.sub(r"~(.+?)~", r"<sub>\1</sub>", t)
    t = re.sub(r"(https?://[^\s<]+[^\s<.,;)])", r'<a href="\1">\1</a>', t)
    return t


def convert(md):
    lines = md.splitlines()
    out, i, title = [], 0, None
    if lines and lines[0].strip() == "---":
        j = lines.index("---", 1)
        for l in lines[1:j]:
            m = re.match(r'title:\s*"(.*)"', l)
            if m:
                title = m.group(1)
        i = j + 1
    if title:
        out.append(f'<p class="title">{inline(title)}</p>')
    while i < len(lines):
        l = lines[i]
        if not l.strip() or l.strip().startswith("<!--"):
            i += 1
            continue
        if l.startswith("# "):
            txt = l[2:].strip()
            brk = ' style="page-break-before:always"' if txt in ("References", "Figure captions",
                                                                    "Supplementary material") else ""
            out.append(f"<h1{brk}>{inline(txt)}</h1>")
            i += 1
            continue
        if l.startswith("## "):
            out.append(f"<h2>{inline(l[3:].strip())}</h2>")
            i += 1
            continue
        m = re.match(r"!\[\]\(FIG:(.+?)\)", l.strip())
        if m:
            name = m.group(1)
            p = FIG / "manuscript" / name
            if not p.exists():
                p = FIG / name
            w = 600 if "gradcam" not in name else 560
            out.append(f'<p class="fig"><img src="{p.as_uri()}" width="{w}"></p>')
            i += 1
            continue
        if l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not set("".join(r)) <= set("-: ")]
            h = "".join(f"<th>{inline(c)}</th>" for c in head)
            b = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
            out.append(f'<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table><p class="after"></p>')
            continue
        if re.match(r"- ", l):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:])
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            continue
        if re.match(r"\d+\. ", l):
            items = []
            while i < len(lines) and re.match(r"\d+\. ", lines[i]):
                items.append(re.sub(r"^\d+\. ", "", lines[i]))
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ol>")
            continue
        para = [l]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||- |\d+\. |!\[)", lines[i]):
            para.append(lines[i])
            i += 1
        txt = " ".join(para)
        cls = ' class="ref"' if re.match(r"(\[\d+\] |E-mail addresses:|ORCID:|\\\* Corresponding)", txt) else ""
        cls = ' class="cap"' if re.match(r"\*\*(Fig\.|Table) ", txt) else cls
        out.append(f"<p{cls}>{inline(txt)}</p>")
    return "\n".join(out)


CSS = """
body { font-family: 'Times New Roman'; font-size: 12pt; }
p { margin: 0 0 8pt 0; line-height: 150%; text-align: justify; }
p.title { font-size: 16pt; font-weight: bold; text-align: left; margin-bottom: 14pt; line-height: 120%; }
h1 { font-family: 'Times New Roman'; font-size: 14pt; font-weight: bold; margin: 18pt 0 8pt 0;
     page-break-after: avoid; }
h2 { font-family: 'Times New Roman'; font-size: 12pt; font-weight: bold; font-style: italic; margin: 12pt 0 6pt 0;
     page-break-after: avoid; }
li { font-family: 'Times New Roman'; font-size: 12pt; line-height: 150%; margin-bottom: 4pt; text-align: justify; }
p.ref { text-align: left; line-height: 115%; margin-bottom: 5pt; }
p.cap { line-height: 120%; margin-top: 10pt; margin-bottom: 4pt; text-align: left; }
p.fig { text-align: center; margin-top: 12pt; margin-bottom: 0; }
p.after { margin: 0 0 6pt 0; line-height: 100%; font-size: 6pt; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; }
th { border-top: 1.5pt solid black; border-bottom: 0.75pt solid black; padding: 2pt 3pt; text-align: left;
     font-weight: bold; vertical-align: bottom; }
td { padding: 1.5pt 3pt; text-align: left; vertical-align: top; }
tbody tr:last-child td { border-bottom: 1.5pt solid black; }
a { color: black; text-decoration: none; }
"""

if __name__ == "__main__":
    md = SRC.read_text(encoding="utf-8-sig")
    md = md.replace("<!-- SUPPLEMENT -->", supplement())
    body = convert(md)
    OUT.write_text(f'<html><head><meta charset="utf-8"><style>{CSS}</style></head><body>\n{body}\n</body></html>',
                   encoding="utf-8")
    print("wrote", OUT)
