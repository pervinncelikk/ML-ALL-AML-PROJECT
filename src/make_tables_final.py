"""Final raporundaki TÜM sayıları ve tabloları deney çıktılarından üretir (elle sayı yazılmaz).

  report/final/numbers_final.tex      : metin içi sayı makroları (\\F...; Türkçe ondalık virgüllü hali ...TR)
  report/final/tab_*_{tr,en}.tex      : LaTeX tablo gövdeleri
Çalıştırma: python src/analyze_final.py && python src/make_tables_final.py
"""
import json
import re

import numpy as np
import pandas as pd

from config import ROOT
from ml_core import GRIDS, METRICS, MODELS, RES, corrected_ci, fold_matrix

OUT = ROOT / "report" / "final"
OUT.mkdir(parents=True, exist_ok=True)
NUM = json.loads((RES / "final_numbers.json").read_text())
NAME = {"en": {"enlr": "EN-LR", "svm": "Linear SVM", "rf": "Random forest", "dt": "Decision tree", "mlp": "MLP (B1)",
               "tabpfn": "TabPFN v2 (B2)", "module_dt": "Module baseline (DT, raw)"},
        "tr": {"enlr": "EA-LR", "svm": "Doğrusal DVM", "rf": "Rastgele orman", "dt": "Karar ağacı", "mlp": "MLP (B1)",
               "tabpfn": "TabPFN v2 (B2)", "module_dt": "Modül taban çizgisi (KA, ham)"}}
ORDER = ["enlr", "svm", "rf", "dt", "mlp", "tabpfn"]
SHORT = {"en": {"enlr": "EN-LR", "svm": "SVM", "rf": "RF", "dt": "DT", "mlp": "MLP (B1)", "tabpfn": "TabPFN (B2)", "module_dt": "Module DT (raw)"},
         "tr": {"enlr": "EA-LR", "svm": "DVM", "rf": "RO", "dt": "KA", "mlp": "MLP (B1)", "tabpfn": "TabPFN (B2)", "module_dt": "Modül KA (ham)"}}
COLS = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
macros = {}


def d(x, nd=3, lang="en"):
    s = f"{x:.{nd}f}"
    return s.replace(".", "{,}") if lang == "tr" else s


def camel(s):
    """LaTeX makro adı: yalnız harf (rakamlar yazıyla)."""
    s = re.sub(r"[^A-Za-z0-9]+", " ", s.replace("gse13159", "gse")).title().replace(" ", "")
    for a, b in zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]):
        s = s.replace(a, b)
    return s


def add(name, v, nd=3):
    name = "F" + camel(name)
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        en = f"{v:,}".replace(",", "{,}"); tr = f"{v:,}".replace(",", ".")
    elif isinstance(v, float):
        if v != 0 and abs(v) < 10 ** (-nd):
            m, e = f"{v:.1e}".split("e")
            en = f"{m}\\times10^{{{int(e)}}}"; tr = f"{m.replace('.', '{,}')}\\times10^{{{int(e)}}}"
        else:
            en = f"{v:.{nd}f}"; tr = en.replace(".", "{,}")
    else:
        en = tr = str(v)
    macros[name] = f"\\newcommand{{\\{name}}}{{{en}}}\n\\newcommand{{\\{name}TR}}{{{tr}}}"


def have(ds, m):
    return f"{ds}_{m}_cv_accuracy" in NUM


# ----------------------------------------------------------------------------- ana sonuç tablosu
def results_table(lang):
    T = {"en": dict(ds="Dataset", prot="Protocol", model="Method", acc="Acc.", bacc="Bal. acc.", prec="Prec.", rec="Recall", spec="Spec.",
                    f1="F1", auc="ROC-AUC", ci="95\\% CI (bal. acc.)", cv="Nested CV", fx="Fixed split", golub="Golub", gse="GSE13159",
                    t="Search (s)"),
         "tr": dict(ds="Veri seti", prot="Protokol", model="Yöntem", acc="Doğr.", bacc="Deng. doğr.", prec="Kesinlik", rec="Duyarl.", spec="Özgüll.",
                    f1="F1", auc="ROC-AUC", ci="\\%95 Gİ (deng. doğr.)", cv="İç içe CV", fx="Sabit bölme", golub="Golub", gse="GSE13159",
                    t="Arama (sn)")}[lang]
    hdr = " & ".join(f"\\textbf{{{T[k]}}}" for k in ("ds", "prot", "model", "acc", "bacc", "ci", "prec", "rec", "spec", "f1", "auc", "t"))
    lines = ["\\begin{tabular}{@{}lllccccccccr@{}}", "\\toprule", hdr + "\\\\", "\\midrule"]
    for ds, dsn in (("golub", T["golub"]), ("gse13159", T["gse"])):
        ms = [m for m in ORDER if have(ds, m)]
        if not ms:
            continue
        # iç içe CV satırları: ortalama ± std; en iyi ortalama kalın
        best = {c: max(NUM[f"{ds}_{m}_cv_{c}"]["mean"] for m in ms) for c in COLS}
        for i, m in enumerate(ms):
            cells = []
            for c in COLS:
                v = NUM[f"{ds}_{m}_cv_{c}"]
                s = f"{d(v['mean'], 3, lang)}$\\pm${d(v['std'], 3, lang)}"
                cells.append(f"\\textbf{{{s}}}" if abs(v["mean"] - best[c]) < 5e-4 else s)
            b = NUM[f"{ds}_{m}_cv_balanced_accuracy"]
            ci = f"[{d(b['lo'], 3, lang)}; {d(b['hi'], 3, lang)}]"
            t = d(NUM[f"{ds}_{m}_time"]["t_search_s"], 1, lang)
            first = f"\\multirow{{{len(ms)}}}{{*}}{{{dsn}}} & \\multirow{{{len(ms)}}}{{*}}{{{T['cv']}}}" if i == 0 else " & "
            lines.append(f"{first} & {SHORT[lang][m]} & {cells[0]} & {cells[1]} & {ci} & " + " & ".join(cells[2:]) + f" & {t}\\\\")
        lines.append("\\cmidrule(l){2-12}")
        fm = [m for m in (["module_dt"] if ds == "golub" else []) + ORDER if f"{ds}_{m}_fixed" in NUM]
        bestf = {c: max(NUM[f"{ds}_{m}_fixed"][c] for m in fm) for c in COLS}
        for i, m in enumerate(fm):
            f = NUM[f"{ds}_{m}_fixed"]
            cells = [(f"\\textbf{{{d(f[c], 3, lang)}}}" if abs(f[c] - bestf[c]) < 5e-4 else d(f[c], 3, lang)) for c in COLS]
            ci = f"[{d(f['balanced_accuracy_lo'], 3, lang)}; {d(f['balanced_accuracy_hi'], 3, lang)}]" if "balanced_accuracy_lo" in f else "--"
            first = f" & \\multirow{{{len(fm)}}}{{*}}{{{T['fx']}}}" if i == 0 else " & "
            lines.append(f"{first} & {SHORT[lang][m]} & {cells[0]} & {cells[1]} & {ci} & " + " & ".join(cells[2:]) + " & --\\\\")
        lines.append("\\midrule" if ds == "golub" and any(have("gse13159", m) for m in ORDER) else "\\bottomrule")
    if not lines[-1].startswith("\\bottomrule"):
        lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (OUT / f"tab_results_{lang}.tex").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------- arama uzayı tablosu
def hparam_table(lang):
    T = {"en": dict(m="Method", p="Parameter", r="Range", s="Scale", sel="Selected (G / S)", log="log", cat="cat.", lin="lin."),
         "tr": dict(m="Yöntem", p="Parametre", r="Aralık", s="Ölçek", sel="Seçilen (G / S)", log="log", cat="kat.", lin="doğr.")}[lang]
    PN = {"select__k": "$k$", "clf__C": "$C$", "clf__l1_ratio": "$\\ell_1$ " + ("oranı" if lang == "tr" else "ratio"),
          "clf__max_features": "max\\_features", "clf__min_samples_leaf": "min\\_leaf", "clf__hidden": ("gizli birim" if lang == "tr" else "hidden units"),
          "clf__dropout": "dropout", "clf__weight_decay": "weight decay", "clf__max_depth": "max\\_depth"}
    SC = {"select__k": T["log"], "clf__C": T["log"], "clf__l1_ratio": T["lin"], "clf__max_features": T["cat"], "clf__min_samples_leaf": T["lin"],
          "clf__hidden": T["log"], "clf__dropout": T["lin"], "clf__weight_decay": T["log"], "clf__max_depth": T["cat"]}
    from bonus_models import BONUS_GRIDS
    grids = {**{m: GRIDS[m] for m in MODELS}, **BONUS_GRIDS}

    def fmtv(v):
        if isinstance(v, float):
            return f"{v:g}".replace(".", "{,}" if lang == "tr" else ".")
        return str(v).replace("_", "\\_")

    def sel(ds, m, p):
        key = f"{ds}_{m}_fixed"
        if key not in NUM:
            return "--"
        bp = json.loads(NUM[key]["best_params"])
        return fmtv(bp[p]) if p in bp else "--"

    lines = ["\\begin{tabular}{@{}lllc@{}}", "\\toprule",
             f"\\textbf{{{T['m']}}} & \\textbf{{{T['p']} ({T['s'].lower()})}} & \\textbf{{{T['r']}}} & \\textbf{{{T['sel']}}}\\\\", "\\midrule"]
    for m, g in grids.items():
        if m not in MODELS and not have("golub", m):
            continue
        for i, (p, vals) in enumerate(g.items()):
            first = f"\\multirow{{{len(g)}}}{{*}}{{{NAME[lang][m].split(' (')[0]}}}" if i == 0 else ""
            lines.append(f"{first} & {PN[p]} ({SC[p]}) & \\{{{', '.join(fmtv(v) for v in vals)}\\}} & {sel('golub', m, p)} / {sel('gse13159', m, p)}\\\\")
        lines.append("\\addlinespace[1pt]")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (OUT / f"tab_hparams_{lang}.tex").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------- ablasyon tablosu (ön işleme)
def nested(tag):
    p = RES / f"nested_{tag}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if len(r["folds"]) == 25 else None


def ablation_table(lang):
    from figs_final import VARIANT_NAME
    vs = [v for v in VARIANT_NAME["en"] if all(nested(f"golub_{m}_{v}") for m in MODELS)]
    if not vs:
        return
    base = "Temel pipeline" if lang == "tr" else "Base pipeline"
    lines = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule",
             f"\\textbf{{{'Seçenek' if lang == 'tr' else 'Variant'}}} & " + " & ".join(f"\\textbf{{{NAME[lang][m]}}}" for m in MODELS) + "\\\\", "\\midrule"]
    row = [base]
    for m in MODELS:
        v = NUM[f"golub_{m}_cv_balanced_accuracy"]
        row.append(f"{d(v['mean'], 3, lang)}$\\pm${d(v['std'], 3, lang)}")
    lines.append(" & ".join(row) + "\\\\")
    for v in vs:
        row = [VARIANT_NAME[lang][v].replace("$_2$", "$_2$")]
        for m in MODELS:
            x = fold_matrix(nested(f"golub_{m}_{v}"), "balanced_accuracy")
            delta = x.mean() - NUM[f"golub_{m}_cv_balanced_accuracy"]["mean"]
            row.append(f"{d(x.mean(), 3, lang)} ({'+' if delta >= 0 else '--'}{d(abs(delta), 3, lang)})")
            add(f"abl {v} {m} bacc", float(x.mean())); add(f"abl {v} {m} delta", float(delta))
        lines.append(" & ".join(row) + "\\\\")
    deltas = [fold_matrix(nested(f"golub_{m}_{v}"), "balanced_accuracy").mean() - NUM[f"golub_{m}_cv_balanced_accuracy"]["mean"]
              for v in vs if v != "pca" for m in MODELS]
    add("abl max abs delta nopca", float(max(abs(x) for x in deltas)))
    add("abl n variants", len(vs))
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / f"tab_ablation_{lang}.tex").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------- ek rapor tabloları
def supp_tables(lang):
    tr = lang == "tr"
    MN = {"accuracy": "Doğruluk" if tr else "Accuracy", "balanced_accuracy": "Dengeli doğr." if tr else "Balanced acc.",
          "precision": "Kesinlik" if tr else "Precision", "recall": "Duyarlılık" if tr else "Recall",
          "specificity": "Özgüllük" if tr else "Specificity", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
    # (1) tüm metrikler için ortalama ± std ve %95 Gİ
    for ds in ("golub", "gse13159"):
        ms = [m for m in ORDER if have(ds, m)]
        if not ms:
            continue
        L = ["\\begin{tabular}{@{}l" + "c" * len(ms) + "@{}}", "\\toprule",
             f"\\textbf{{{'Metrik' if tr else 'Metric'}}} & " + " & ".join(f"\\textbf{{{NAME[lang][m]}}}" for m in ms) + "\\\\", "\\midrule"]
        for c in METRICS:
            row = [MN[c]]
            for m in ms:
                v = NUM[f"{ds}_{m}_cv_{c}"]
                row.append(f"{d(v['mean'], 3, lang)}$\\pm${d(v['std'], 3, lang)} [{d(v['lo'], 3, lang)}; {d(v['hi'], 3, lang)}]")
            L.append(" & ".join(row) + "\\\\")
        L.append("\\midrule")
        L.append(("TN / FP / FN / TP (5 tekrar toplamı)" if tr else "TN / FP / FN / TP (sum of 5 repeats)") + " & " +
                 " & ".join(" / ".join(str(int(x)) for x in NUM[f"{ds}_{m}_cv_cm"]) for m in ms) + "\\\\")
        L.append(("Arama / yeniden eğitim (sn); tahmin (ms)" if tr else "Search / refit (s); predict (ms)") + " & " +
                 " & ".join(f"{d(NUM[f'{ds}_{m}_time']['t_search_s'], 1, lang)} / {d(NUM[f'{ds}_{m}_time']['t_refit_s'], 2, lang)}; {d(NUM[f'{ds}_{m}_time']['t_predict_ms'], 1, lang)}" for m in ms) + "\\\\")
        L.append(("Seçilen $k$ dağılımı (25 kat)" if tr else "Selected $k$ counts (25 folds)") + " & " +
                 " & ".join(", ".join(f"{k}:{v}" for k, v in NUM[f"{ds}_{m}_k_counts"].items()) for m in ms) + "\\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (OUT / f"supp_cv_{ds}_{lang}.tex").write_text("\n".join(L), encoding="utf-8")
        # (2) sabit bölme, bootstrap Gİ ile
        fm = [m for m in (["module_dt"] if ds == "golub" else []) + ORDER if f"{ds}_{m}_fixed" in NUM]
        L = ["\\begin{tabular}{@{}l" + "c" * len(fm) + "@{}}", "\\toprule",
             f"\\textbf{{{'Metrik' if tr else 'Metric'}}} & " + " & ".join(f"\\textbf{{{NAME[lang][m].replace(' (KA, ham)', '').replace(' (DT, raw)', '')}}}" for m in fm) + "\\\\", "\\midrule"]
        for c in METRICS:
            row = [MN[c]]
            for m in fm:
                f = NUM[f"{ds}_{m}_fixed"]
                ci = f" [{d(f[c + '_lo'], 2, lang)}; {d(f[c + '_hi'], 2, lang)}]" if c + "_lo" in f else ""
                row.append(d(f[c], 3, lang) + ci)
            L.append(" & ".join(row) + "\\\\")
        L.append("TN / FP / FN / TP & " + " & ".join(" / ".join(str(int(NUM[f"{ds}_{m}_fixed"][x])) for x in ("tn", "fp", "fn", "tp")) for m in fm) + "\\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (OUT / f"supp_fixed_{ds}_{lang}.tex").write_text("\n".join(L), encoding="utf-8")
        # (3) istatistiksel testler
        for key, tag in ((f"{ds}_tests_ml", "ml"), (f"{ds}_tests_all", "all")):
            T = NUM.get(key)
            if not T:
                continue
            L = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
                 ("\\textbf{Metrik} & \\textbf{Karşılaştırma} & \\textbf{Ort. fark} & \\textbf{Wilcoxon $p$} & \\textbf{Holm $p$} & \\textbf{Düz. $t$ $p$} & \\textbf{Holm $p$}" if tr else
                  "\\textbf{Metric} & \\textbf{Comparison} & \\textbf{Mean diff.} & \\textbf{Wilcoxon $p$} & \\textbf{Holm $p$} & \\textbf{Corr. $t$ $p$} & \\textbf{Holm $p$}") + "\\\\", "\\midrule"]
            for c in ("balanced_accuracy", "roc_auc", "accuracy"):
                if f"{c}_friedman" in T:
                    fr = T[f"{c}_friedman"]
                    L.append(f"{MN[c]} & Friedman $\\chi^2$={d(fr['chi2'], 2, lang)} & & {d(fr['p'], 4, lang)} & & & \\\\")
                for k, v in T.items():
                    if k.startswith(c + "_") and "_vs_" in k:
                        a_, b_ = k[len(c) + 1:].split("_vs_")
                        L.append(f" & {NAME[lang][a_].split(' (')[0]} -- {NAME[lang][b_].split(' (')[0]} & {d(v['mean_diff'], 4, lang)} & {d(v['wilcoxon_p'], 4, lang)} & {d(v['wilcoxon_p_holm'], 4, lang)} & {d(v['corr_t_p'], 4, lang)} & {d(v['corr_t_p_holm'], 4, lang)}\\\\")
            L += ["\\bottomrule", "\\end{tabular}"]
            (OUT / f"supp_tests_{ds}_{tag}_{lang}.tex").write_text("\n".join(L), encoding="utf-8")
    # (4) k eğrisi
    ks = [5, 10, 20, 50, 100, 200, 500, 1000, "all"]
    if all(nested(f"golub_{m}_k{k}") for m in MODELS for k in ks):
        L = ["\\begin{tabular}{@{}l" + "c" * len(ks) + "@{}}", "\\toprule",
             "$k$ & " + " & ".join(str(k) if k != "all" else ("tümü" if tr else "all") for k in ks) + "\\\\", "\\midrule"]
        for m in MODELS:
            L.append(NAME[lang][m] + " & " + " & ".join(
                f"{d(fold_matrix(nested(f'golub_{m}_k{k}'), 'balanced_accuracy').mean(), 3, lang)}$\\pm${d(fold_matrix(nested(f'golub_{m}_k{k}'), 'balanced_accuracy').std(ddof=1), 3, lang)}" for k in ks) + "\\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (OUT / f"supp_kcurve_{lang}.tex").write_text("\n".join(L), encoding="utf-8")
    # (5) arama stratejileri
    p = RES / "search_comparison.json"
    if p.exists():
        J = json.loads(p.read_text())
        SN = {"grid": "Izgara" if tr else "Grid", "random": "Rastgele" if tr else "Randomized", "optuna": "Bayesian (Optuna/TPE)"}
        L = ["\\begin{tabular}{@{}llccc@{}}", "\\toprule",
             ("\\textbf{Yöntem} & \\textbf{Arama} & \\textbf{Deneme} & \\textbf{Dengeli doğr.} & \\textbf{Süre (sn/kat)}" if tr else
              "\\textbf{Method} & \\textbf{Search} & \\textbf{Trials} & \\textbf{Balanced acc.} & \\textbf{Time (s/fold)}") + "\\\\", "\\midrule"]
        for m in J:
            for sname, v in J[m].items():
                L.append(f"{NAME[lang][m]} & {SN[sname]} & {v[0]['n_eval']} & {d(np.mean([x['bacc'] for x in v]), 3, lang)}$\\pm${d(np.std([x['bacc'] for x in v], ddof=1), 3, lang)} & {d(np.mean([x['time_s'] for x in v]), 1, lang)}\\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (OUT / f"supp_search_{lang}.tex").write_text("\n".join(L), encoding="utf-8")
    # (6) aktarım
    p = RES / "transfer.json"
    if p.exists():
        J = json.loads(p.read_text())
        L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
             ("\\textbf{Yön} & \\textbf{Yöntem} & \\textbf{$k$} & \\textbf{Doğr.} & \\textbf{Deng. doğr. [\\%95 Gİ]} & \\textbf{Duyarl. / Özgüll.} & \\textbf{ROC-AUC}" if tr else
              "\\textbf{Direction} & \\textbf{Method} & \\textbf{$k$} & \\textbf{Acc.} & \\textbf{Bal. acc. [95\\% CI]} & \\textbf{Recall / Spec.} & \\textbf{ROC-AUC}") + "\\\\", "\\midrule"]
        for direction, lab in (("golub_to_gse13159", "Golub $\\rightarrow$ GSE13159"), ("gse13159_to_golub", "GSE13159 $\\rightarrow$ Golub")):
            for m in ORDER:
                v = J.get(f"{m}_{direction}")
                if not v:
                    continue
                mm = v["metrics"]
                L.append(f"{lab} & {NAME[lang][m]} & {v['best_params']['select__k']} & {d(mm['accuracy'], 3, lang)} & {d(mm['balanced_accuracy'], 3, lang)} [{d(v['ci']['balanced_accuracy'][0], 3, lang)}; {d(v['ci']['balanced_accuracy'][1], 3, lang)}] & {d(mm['recall'], 3, lang)} / {d(mm['specificity'], 3, lang)} & {d(mm['roc_auc'], 3, lang)}\\\\")
            L.append("\\addlinespace[2pt]")
        L[-1] = "\\bottomrule"
        L.append("\\end{tabular}")
        (OUT / f"supp_transfer_{lang}.tex").write_text("\n".join(L), encoding="utf-8")
    # (7) GSE13159 alt tip bazında hata
    E = NUM.get("gse13159_errors")
    if E:
        ms = [m for m in ORDER if m in E]
        subs = list(E[ms[0]]["by_subtype"].keys())
        L = ["\\begin{tabular}{@{}lr" + "c" * len(ms) + "@{}}", "\\toprule",
             ("\\textbf{MILE alt tipi} & \\textbf{$n$} & " if tr else "\\textbf{MILE subtype} & \\textbf{$n$} & ") + " & ".join(f"\\textbf{{{NAME[lang][m].split(' (')[0]}}}" for m in ms) + "\\\\", "\\midrule"]
        for sname in sorted(subs, key=lambda q: -np.mean([E[m]["by_subtype"][q]["err_rate"] for m in ms])):
            L.append(f"{sname} & {E[ms[0]]['by_subtype'][sname]['n']} & " + " & ".join(d(100 * E[m]["by_subtype"][sname]["err_rate"], 1, lang) for m in ms) + "\\\\")
        L.append("\\midrule")
        for key, lab in (("err_rate", "Tümü" if tr else "All"), ("err_rate_bm", "Kemik iliği" if tr else "Bone marrow"), ("err_rate_pb", "Periferik kan" if tr else "Peripheral blood"),
                         ("err_rate_corr_outliers", "Korelasyon aykırıları" if tr else "Correlation outliers")):
            n = {"err_rate": 1292, "err_rate_bm": 1292 - E["n_pb"], "err_rate_pb": E["n_pb"], "err_rate_corr_outliers": E["n_corr_outliers"]}[key]
            L.append(f"{lab} & {n} & " + " & ".join(d(100 * E[m][key], 1, lang) for m in ms) + "\\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (OUT / f"supp_gse_errors_{lang}.tex").write_text("\n".join(L), encoding="utf-8")
    # (9) yorumlanabilirlik: en önemli 10 gen ve kararlı çekirdek genler
    pI = RES / "interpret.json"
    if pI.exists():
        J = json.loads(pI.read_text())
        for ds in ("golub", "gse13159"):
            if ds not in J:
                continue
            L = ["\\begin{tabular}{@{}r" + "lr" * 3 + "@{}}", "\\toprule",
                 "\\# & " + " & ".join(f"\\textbf{{{NAME[lang][m]}}} & " + ("\\textbf{önem}" if tr else "\\textbf{imp.}") for m in MODELS) + "\\\\", "\\midrule"]
            for i in range(10):
                row = [str(i + 1)]
                for m in MODELS:
                    t = J[ds][m]["top10_perm"][i]
                    g = t["symbol"] if isinstance(t["symbol"], str) else t["feature"]
                    row += [str(g).replace("_", "\\_"), d(t["perm_importance"], 4, lang)]
                L.append(" & ".join(row) + "\\\\")
            L.append("\\midrule")
            for key, lab in (("n_input_final", "Nihai modele giren gen" if tr else "Genes entering final model"),
                             ("n_nonzero_final", "Sıfırdan farklı ağırlıklı gen" if tr else "Genes with non-zero weight"),
                             ("n_selected_all25", "25 katın tümünde seçilen gen" if tr else "Genes selected in all 25 folds"),
                             ("n_selected_any", "En az bir katta seçilen gen" if tr else "Genes selected in at least one fold")):
                L.append(f"\\multicolumn{{2}}{{@{{}}l}}{{{lab}}} & " + " & & ".join(str(J[ds][m][key]) for m in MODELS) + "\\\\")
            L += ["\\bottomrule", "\\end{tabular}"]
            (OUT / f"supp_topgenes_{ds}_{lang}.tex").write_text("\n".join(L), encoding="utf-8")
            (OUT / f"supp_core_{ds}.tex").write_text(", ".join(J[ds]["core20_common_symbols"]).replace("_", "\\_"), encoding="utf-8")
        if "cross" in J:
            (OUT / "supp_core_cross.tex").write_text(", ".join(J["cross"]["common"]), encoding="utf-8")
    # (8) Golub: merkezlere göre hatalar
    G = NUM.get("golub_errors_by_source")
    if G:
        ms = [m for m in ["module_dt"] + ORDER if f"{m}_fixed" in G]
        L = ["\\begin{tabular}{@{}lccl@{}}", "\\toprule",
             ("\\textbf{Yöntem} & \\textbf{Görülen merkez} & \\textbf{Görülmeyen merkez} & \\textbf{Yanlış sınıflanan hastalar (merkez/doku/sınıf)}" if tr else
              "\\textbf{Method} & \\textbf{Seen centre} & \\textbf{Unseen centre} & \\textbf{Misclassified patients (centre/tissue/class)}") + "\\\\", "\\midrule"]
        for m in ms:
            v = G[f"{m}_fixed"]
            L.append(f"{NAME[lang][m]} & {v['err_seen']}/{G['test_n_seen']} & {v['err_unseen']}/{G['test_n_unseen']} & " +
                     ", ".join(f"{p_} ({s_})" for p_, s_ in zip(v["patients"], v["sources"])) + "\\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        (OUT / f"supp_golub_sources_{lang}.tex").write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------- metin içi makrolar
def text_macros():
    for ds in ("golub", "gse13159"):
        for m in ORDER:
            if not have(ds, m):
                continue
            for c in METRICS:
                v = NUM[f"{ds}_{m}_cv_{c}"]
                add(f"{ds} {m} cv {c}", v["mean"]); add(f"{ds} {m} cv {c} sd", v["std"])
                add(f"{ds} {m} cv {c} lo", v["lo"]); add(f"{ds} {m} cv {c} hi", v["hi"])
            tn, fp, fn, tp = NUM[f"{ds}_{m}_cv_cm"]
            add(f"{ds} {m} cv errors", int(fp + fn)); add(f"{ds} {m} cv fp", int(fp)); add(f"{ds} {m} cv fn", int(fn))
            t = NUM[f"{ds}_{m}_time"]
            add(f"{ds} {m} tsearch", t["t_search_s"], 1); add(f"{ds} {m} trefit", t["t_refit_s"], 2); add(f"{ds} {m} tpred", t["t_predict_ms"], 1)
        for m in ["module_dt"] + ORDER:
            if f"{ds}_{m}_fixed" not in NUM:
                continue
            f = NUM[f"{ds}_{m}_fixed"]
            for c in METRICS:
                add(f"{ds} {m} fx {c}", f[c])
            add(f"{ds} {m} fx errors", int(f["fp"] + f["fn"])); add(f"{ds} {m} fx fn", int(f["fn"])); add(f"{ds} {m} fx fp", int(f["fp"]))
            if "balanced_accuracy_lo" in f:
                add(f"{ds} {m} fx bacc lo", f["balanced_accuracy_lo"]); add(f"{ds} {m} fx bacc hi", f["balanced_accuracy_hi"])
        for key in (f"{ds}_tests_ml", f"{ds}_tests_all"):
            for k, v in NUM.get(key, {}).items():
                tag = "ml" if key.endswith("ml") else "all"
                for kk, vv in v.items():
                    add(f"{ds} t{tag} {k} {kk}", float(vv))
        for k, v in NUM.get(f"{ds}_as2", {}).items():
            add(f"{ds} astwo {k} diff", v["diff"]); add(f"{ds} astwo {k} pctlo", v["pct_lo"]); add(f"{ds} astwo {k} pcthi", v["pct_hi"])
        for k, v in NUM.get(f"{ds}_fixed_mcnemar", {}).items():
            add(f"{ds} mcn {k} p", float(v["p"]))
    G = NUM.get("golub_errors_by_source")
    if G:
        add("src test seen", int(G["test_n_seen"])); add("src test unseen", int(G["test_n_unseen"]))
        for m in ["module_dt"] + ORDER:
            if f"{m}_fixed" in G:
                add(f"src {m} fx seen", int(G[f"{m}_fixed"]["err_seen"])); add(f"src {m} fx unseen", int(G[f"{m}_fixed"]["err_unseen"]))
            if f"{m}_cv" in G:
                add(f"src {m} cv unseen rate", 100 * G[f"{m}_cv"]["err_rate_unseen_centers"], 1)
                add(f"src {m} cv seen rate", 100 * G[f"{m}_cv"]["err_rate_seen_centers"], 1)
    E = NUM.get("gse13159_errors")
    if E:
        for m in ORDER:
            if m in E:
                add(f"gse err {m} always", int(E[m]["n_always_wrong"])); add(f"gse err {m} ever", int(E[m]["n_ever_wrong"]))
                add(f"gse err {m} burkitt", 100 * E[m]["by_subtype"]["mature B-ALL with t(8;14)"]["err_rate"], 1)
                add(f"gse err {m} tall", 100 * E[m]["by_subtype"]["T-ALL"]["err_rate"], 1)
                add(f"gse err {m} pb", 100 * E[m]["err_rate_pb"], 1); add(f"gse err {m} bm", 100 * E[m]["err_rate_bm"], 1)
                add(f"gse err {m} outl", 100 * E[m]["err_rate_corr_outliers"], 1)
    # türetilmiş özetler (metinde "en az / en çok" ifadeleri için)
    for ds in ("golub", "gse13159"):
        ml = [m for m in MODELS if have(ds, m)]
        if len(ml) == 3:
            for c, short in (("balanced_accuracy", "bacc"), ("roc_auc", "auc"), ("accuracy", "acc")):
                vals = [NUM[f"{ds}_{m}_cv_{c}"]["mean"] for m in ml]
                add(f"{ds} ml {short} min", float(min(vals))); add(f"{ds} ml {short} max", float(max(vals)))
        for key, tag in ((f"{ds}_tests_ml", "ml"), (f"{ds}_tests_all", "all")):
            T = NUM.get(key)
            if T:
                for c, short in (("balanced_accuracy", "bacc"), ("roc_auc", "auc")):
                    pw = [v for k, v in T.items() if k.startswith(c + "_") and "_vs_" in k]
                    add(f"{ds} {tag} {short} min wilcoxon holm", float(min(x["wilcoxon_p_holm"] for x in pw)))
                    add(f"{ds} {tag} {short} min corrt p", float(min(x["corr_t_p"] for x in pw)))
                    add(f"{ds} {tag} {short} max abs diff", float(max(abs(x["mean_diff"]) for x in pw)))
    p_tr = RES / "transfer.json"
    if p_tr.exists():
        J = json.loads(p_tr.read_text())
        for direction, short in (("golub_to_gse13159", "gtos"), ("gse13159_to_golub", "stog")):
            v = [J[f"{m}_{direction}"]["metrics"] for m in MODELS if f"{m}_{direction}" in J]
            if len(v) == 3:
                add(f"tr ml {short} bacc min", float(min(x["balanced_accuracy"] for x in v)))
                add(f"tr ml {short} bacc max", float(max(x["balanced_accuracy"] for x in v)))
                add(f"tr ml {short} auc min", float(min(x["roc_auc"] for x in v)))
    for ds in ("golub", "gse13159"):
        if have(ds, "tabpfn"):
            add(f"{ds} tabpfn tpred sec", NUM[f"{ds}_tabpfn_time"]["t_predict_ms"] / 1000, 1)
    if "gse13159_fixed_n" in NUM:
        add("gse ntrain", int(NUM["gse13159_fixed_n"]["train"])); add("gse ntest", int(NUM["gse13159_fixed_n"]["test"]))
    ex = NUM.get("golub_module_dt_extra")
    if ex:
        add("module depth", int(ex["depth"])); add("module leaves", int(ex["n_leaves"])); add("module ninf", int(ex["n_inf_raw"]))
    # k eğrisi
    for m in MODELS:
        for k in [5, 10, 20, 50, 100, 200, 500, 1000, "all"]:
            r = nested(f"golub_{m}_k{k}")
            if r:
                add(f"kcurve {m} k{k}", float(fold_matrix(r, "balanced_accuracy").mean()))
    for name in ("leakage_demo", "search_comparison", "transfer", "interpret", "loss_curves"):
        p = RES / f"{name}.json"
        if not p.exists():
            continue
        J = json.loads(p.read_text())
        if name == "leakage_demo":
            for lm in J:
                for mode in J[lm]:
                    for c, v in J[lm][mode].items():
                        add(f"leak {lm} {mode} {c}", float(v))
        if name == "search_comparison":
            for m in J:
                for s in J[m]:
                    add(f"search {m} {s} bacc", float(np.mean([x["bacc"] for x in J[m][s]])))
                    add(f"search {m} {s} time", float(np.mean([x["time_s"] for x in J[m][s]])), 1)
                    add(f"search {m} {s} neval", int(J[m][s][0]["n_eval"]))
        if name == "transfer":
            add("transfer ncommon", int(J["n_common"]))
            for k, v in J.items():
                if isinstance(v, dict):
                    for c in ("accuracy", "balanced_accuracy", "roc_auc", "recall", "specificity"):
                        add(f"tr {k} {c}", float(v["metrics"][c]))
                    add(f"tr {k} bacc lo", float(v["ci"]["balanced_accuracy"][0])); add(f"tr {k} bacc hi", float(v["ci"]["balanced_accuracy"][1]))
                    add(f"tr {k} k", int(v["best_params"]["select__k"]))
        if name == "interpret":
            for ds in ("golub", "gse13159"):
                if ds not in J:
                    continue
                for m in MODELS:
                    for c in ("n_input_final", "n_nonzero_final", "n_perm_positive", "n_selected_all25", "n_nonzero_all25", "n_selected_any"):
                        add(f"int {ds} {m} {c}", int(J[ds][m][c]))
                add(f"int {ds} core common", len(J[ds]["core20_common_symbols"]))
                for m in MODELS:
                    add(f"int {ds} core {m}", int(J[ds]["core20_sizes"][m]))
            if "cross" in J:
                add("int cross common", len(J["cross"]["common"]))
    (OUT / "numbers_final.tex").write_text("% Otomatik üretilir: python src/make_tables_final.py — elle düzenlemeyin.\n" + "\n".join(macros.values()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    for lang in ("tr", "en"):
        results_table(lang)
        hparam_table(lang)
        ablation_table(lang)
        supp_tables(lang)
    text_macros()
    print(len(macros), "makro yazıldı ->", OUT)
