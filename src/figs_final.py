"""Final raporu şekilleri (TR ve EN): CV skor dağılımları, ROC/PR eğrileri, karışıklık matrisleri,
hiperparametre duyarlılığı, öznitelik sayısı (k) – performans eğrisi, özellik önemi, kayıp eğrileri.
Tüm şekiller results/tables/final/ altındaki deney çıktılarından üretilir.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from config import C_ALL, C_AML, GREY
from ml_core import MODELS, RES, corrected_ci, fold_matrix
from plotstyle import COL_W, FULL_W, save

MC = {"enlr": "#6250d6", "svm": "#1baf7a", "rf": "#eda100", "dt": GREY, "mlp": "#e87ba4", "tabpfn": "#e34948"}
MK = {"enlr": "o", "svm": "s", "rf": "^", "dt": "x", "mlp": "D", "tabpfn": "v"}
LS = {"enlr": "-", "svm": "--", "rf": "-.", "dt": ":", "mlp": (0, (5, 1)), "tabpfn": (0, (3, 1, 1, 1))}
NAME = {"en": {"enlr": "EN-LR", "svm": "SVM", "rf": "RF", "dt": "DT", "mlp": "MLP", "tabpfn": "TabPFN"},
        "tr": {"enlr": "EA-LR", "svm": "DVM", "rf": "RO", "dt": "KA", "mlp": "MLP", "tabpfn": "TabPFN"}}
L = {
    "en": dict(bacc="Balanced accuracy", fold="per outer fold (25)", fpr="False positive rate", tpr="True positive rate (sensitivity)",
               rec="Recall", prec="Precision", k="Number of selected genes k", all="all", pred="Predicted", true="True",
               inner="mean inner-CV balanced acc.", test_s="test", imp="Permutation importance (loss increase)", epoch="Epoch", loss="Loss",
               train="train", val="validation", fixed="fixed 38/34", fixed_gen="fixed split", cv="nested CV", C="C (inverse regularization)",
               leaf="min. samples per leaf", size="Training samples", golub="Golub", gse="GSE13159", time="Search time per outer fold (s)",
               nested5="5x5 nested CV (360 predictions)", test34="Independent test (34)", up_aml="higher in AML", up_all="higher in ALL",
               logloss="Log-loss", hinge="Hinge loss", chance="chance", variant="Preprocessing variant", delta="Δ balanced accuracy vs. base"),
    "tr": dict(bacc="Dengeli doğruluk", fold="dış kat başına (25)", fpr="Yanlış pozitif oranı", tpr="Doğru pozitif oranı (duyarlılık)",
               rec="Duyarlılık (recall)", prec="Kesinlik (precision)", k="Seçilen gen sayısı k", all="tümü", pred="Tahmin", true="Gerçek",
               inner="iç CV ort. dengeli doğr.", test_s="test", imp="Permütasyon önemi (kayıp artışı)", epoch="Epoch", loss="Kayıp",
               train="eğitim", val="doğrulama", fixed="sabit 38/34", fixed_gen="sabit bölme", cv="iç içe CV", C="C (ters düzenlileştirme)",
               leaf="yaprak başına min. örnek", size="Eğitim örneği sayısı", golub="Golub", gse="GSE13159", time="Dış kat başına arama süresi (sn)",
               nested5="5x5 iç içe CV (360 tahmin)", test34="Bağımsız test (34)", up_aml="AML'de yüksek", up_all="ALL'de yüksek",
               logloss="Log-kayıp", hinge="Menteşe kaybı", chance="şans", variant="Ön işleme seçeneği", delta="Temele göre Δ dengeli doğruluk"),
}


def nested(tag):
    p = RES / f"nested_{tag}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if len(r["folds"]) == 25 else None


def models_for(ds):
    return [m for m in MODELS + ["dt", "mlp", "tabpfn"] if nested(f"{ds}_{m}")]


def per_repeat(res):
    """Her tekrar için birleştirilmiş kat dışı (out-of-fold) tahminler."""
    out = {}
    for d in res["folds"]:
        o = out.setdefault(d["repeat"], {"y": [], "s": [], "p": []})
        o["y"] += d["y_true"]; o["s"] += d["score"]; o["p"] += d["pred"]
    return [{k: np.array(v) for k, v in o.items()} for o in out.values()]


# ----------------------------------------------------------------------------- 1. CV skor dağılımları
def fig_cv_box(lang, T):
    dss = [d for d in ("golub", "gse13159") if models_for(d)]
    fig, axs = plt.subplots(1, len(dss), figsize=(COL_W, 1.75), sharey=False, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, ds in zip(axs[0], dss):
        ms = models_for(ds)
        for i, m in enumerate(ms):
            x = fold_matrix(nested(f"{ds}_{m}"), "balanced_accuracy")
            ax.boxplot(x, positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=MC[m] + "33", edgecolor=MC[m], linewidth=0.7),
                       medianprops=dict(color=MC[m], linewidth=1.2), whiskerprops=dict(color=MC[m], linewidth=0.7),
                       capprops=dict(color=MC[m], linewidth=0.7))
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(x)), x, s=4, color=MC[m], alpha=0.75, linewidths=0, zorder=3)
            ax.scatter([i], [x.mean()], marker="D", s=11, color="white", edgecolors="#2b2b2a", linewidths=0.6, zorder=4)
            fx = fixed_metric(ds, m, "balanced_accuracy")
            if fx is not None:
                ax.scatter([i + 0.36], [fx], marker="*", s=22, color="#2b2b2a", linewidths=0, zorder=5)
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([NAME[lang][m] for m in ms], rotation=35, ha="right")
        ax.set_title(f"({'ab'[dss.index(ds)]}) {T['golub'] if ds == 'golub' else T['gse']}")
        ax.grid(axis="y"); ax.set_axisbelow(True)
        ax.set_ylim((0.62, 1.012) if ds == "golub" else (0.93, 1.002))
    axs[0][0].set_ylabel(T["bacc"])
    fig.text(0.5, -0.03, f"◇ {'ortalama' if lang == 'tr' else 'mean'}   ★ {T['fixed_gen']}", ha="center", fontsize=6)
    fig.tight_layout(w_pad=0.6)
    save(fig, "final_cv_box", lang)


def fixed_metric(ds, m, metric):
    p = RES / f"fixed_{ds}.json"
    if p.exists():
        d = json.loads(p.read_text())
        if m in d:
            return d[m]["metrics"][metric]
    q = RES / f"fixed_{ds}_{m}.json"
    if q.exists():
        return json.loads(q.read_text())["metrics"][metric]
    return None


def fixed_pred(ds, m):
    p = RES / f"fixed_{ds}.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    if m in d:
        return d[m]
    q = RES / f"fixed_{ds}_{m}.json"
    return json.loads(q.read_text()) if q.exists() else None


# ----------------------------------------------------------------------------- 2. ROC ve PR eğrileri
def fig_roc_pr(lang, T, ds="golub", name="final_roc_pr"):
    T = dict(T, fixed=T["fixed"] if ds == "golub" else T["fixed_gen"])
    ms = [m for m in models_for(ds) if m != "dt"] + (["dt"] if nested(f"{ds}_dt") else [])
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.05))
    grid = np.linspace(0, 1, 201)
    for m in ms:
        reps = per_repeat(nested(f"{ds}_{m}"))
        tprs, precs = [], []
        for o in reps:
            f, t, _ = roc_curve(o["y"], o["s"])
            tprs.append(np.interp(grid, f, t)); tprs[-1][0] = 0
            p, r, _ = precision_recall_curve(o["y"], o["s"])
            precs.append(np.interp(grid, r[::-1], p[::-1]))
        auc = fold_matrix(nested(f"{ds}_{m}"), "roc_auc").mean()
        ap = fold_matrix(nested(f"{ds}_{m}"), "pr_auc").mean()
        axs[0].plot(grid, np.mean(tprs, 0), color=MC[m], ls=LS[m], label=f"{NAME[lang][m]} ({auc:.3f})".replace(".", "," if lang == "tr" else "."))
        axs[0].fill_between(grid, np.min(tprs, 0), np.max(tprs, 0), color=MC[m], alpha=0.12, linewidth=0)
        axs[1].plot(grid, np.mean(precs, 0), color=MC[m], ls=LS[m], label=f"{NAME[lang][m]} ({ap:.3f})".replace(".", "," if lang == "tr" else "."))
        fp = fixed_pred(ds, m)
        if fp is not None:
            f, t, _ = roc_curve(fp["y_true"], fp["score"])
            a = fp["metrics"]["roc_auc"]
            axs[2].plot(f, t, color=MC[m], ls=LS[m], label=f"{NAME[lang][m]} ({a:.3f})".replace(".", "," if lang == "tr" else "."))
    for ax in (axs[0], axs[2]):
        ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=0.6, ls=":")
        ax.set_xlabel(T["fpr"]); ax.set_ylabel(T["tpr"]); ax.set_xlim(-0.01, 0.4); ax.set_ylim(0.55, 1.01)
    axs[1].set_xlabel(T["rec"]); axs[1].set_ylabel(T["prec"]); axs[1].set_xlim(0.5, 1.005); axs[1].set_ylim(0.55, 1.01)
    cvn = T["cv"]
    axs[0].set_title(f"(a) ROC, {cvn} (AUC)"); axs[1].set_title(f"(b) PR, {cvn} (AP)"); axs[2].set_title(f"(c) ROC, {T['fixed']} (AUC)")
    for ax in axs:
        ax.grid(True); ax.set_axisbelow(True); ax.legend(loc="lower right" if ax is not axs[1] else "lower left", frameon=False, handlelength=2.6)
    fig.tight_layout(w_pad=1.0)
    save(fig, name, lang)


# ----------------------------------------------------------------------------- 3. Karışıklık matrisleri
def fig_cm(lang, T, ds="golub", name="final_confusion"):
    T = dict(T, fixed=T["fixed"] if ds == "golub" else T["fixed_gen"])
    ms = [m for m in models_for(ds) if m != "dt"]
    fig, axs = plt.subplots(2, len(ms), figsize=(COL_W if len(ms) <= 3 else FULL_W * 0.72, 2.15), squeeze=False)
    for j, m in enumerate(ms):
        res = nested(f"{ds}_{m}")
        cm_cv = np.sum([[d["metrics"]["tn"], d["metrics"]["fp"], d["metrics"]["fn"], d["metrics"]["tp"]] for d in res["folds"]], 0).reshape(2, 2)
        fp = fixed_pred(ds, m)
        mm = fp["metrics"] if fp else None
        cm_fx = np.array([[mm["tn"], mm["fp"]], [mm["fn"], mm["tp"]]]) if mm else None
        for i, cm in enumerate((cm_cv, cm_fx)):
            ax = axs[i][j]
            if cm is None:
                ax.axis("off"); continue
            frac = cm / cm.sum(1, keepdims=True)
            ax.imshow(frac, cmap="Blues", vmin=0, vmax=1.25)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{cm[a, b]}", ha="center", va="center", fontsize=7, color="white" if frac[a, b] > 0.7 else "#2b2b2a")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["ALL", "AML"] if i == 1 else []); ax.set_yticklabels(["ALL", "AML"] if j == 0 else [])
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(NAME[lang][m])
            if j == 0:
                ax.set_ylabel(f"{T['cv'] if i == 0 else T['fixed']}\n{T['true']}", fontsize=6.5)
            if i == 1:
                ax.set_xlabel(T["pred"])
    fig.tight_layout(w_pad=0.3, h_pad=0.4)
    save(fig, name, lang)


# ----------------------------------------------------------------------------- 4. k eğrisi + hiperparametre duyarlılığı
K_CURVE = [5, 10, 20, 50, 100, 200, 500, 1000, "all"]


def fig_k_hp(lang, T):
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 1.95), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axs[0]
    for m in MODELS:
        xs, mu, lo, hi = [], [], [], []
        for i, k in enumerate(K_CURVE):
            r = nested(f"golub_{m}_k{k}")
            if r is None:
                continue
            a, _, l, h = corrected_ci(fold_matrix(r, "balanced_accuracy"), 4, 1)
            xs.append(i); mu.append(a); lo.append(l); hi.append(h)
        if xs:
            off = (MODELS.index(m) - 1) * 0.12
            ax.errorbar(np.array(xs) + off, mu, yerr=[np.array(mu) - lo, np.array(hi) - mu], color=MC[m], marker=MK[m], ms=3,
                        ls=LS[m], lw=1, elinewidth=0.5, capsize=1.5, label=NAME[lang][m])
    ax.set_xticks(range(len(K_CURVE))); ax.set_xticklabels([str(k) if k != "all" else T["all"] for k in K_CURVE], rotation=40, ha="right")
    ax.set_xlabel(T["k"]); ax.set_ylabel(T["bacc"]); ax.set_title("(a) " + ("k – performans" if lang == "tr" else "k vs. performance"))
    ax.grid(axis="y"); ax.set_axisbelow(True); ax.legend(frameon=False, loc="lower right", ncols=3, handlelength=2.4, columnspacing=0.8)
    ax.set_ylim(0.78, 1.005)
    # duyarlılık ısı haritaları: 25 dış katın iç CV ortalamaları
    for ax, m, pcol, plab in ((axs[1], "svm", "clf__C", T["C"]), (axs[2], "enlr", "clf__C", T["C"])):
        res = nested(f"golub_{m}")
        P = [json.loads(s) for s in res["folds"][0]["grid_params"]]
        S = np.mean([d["grid_mean_bacc"] for d in res["folds"]], 0)
        df = pd.DataFrame(P).assign(score=S).groupby([pcol, "select__k"]).score.mean().unstack()
        im = ax.imshow(df.values, cmap="Blues", vmin=min(0.8, df.values.min()), vmax=1.0, aspect="auto", origin="lower")
        for a in range(df.shape[0]):
            for b in range(df.shape[1]):
                v = df.values[a, b]
                ax.text(b, a, f"{v:.2f}".replace(".", "," if lang == "tr" else "."), ha="center", va="center", fontsize=5.8,
                        color="white" if v > 0.93 else "#2b2b2a")
        ax.set_xticks(range(df.shape[1])); ax.set_xticklabels(df.columns)
        ax.set_yticks(range(df.shape[0])); ax.set_yticklabels([f"{c:g}".replace(".", "," if lang == "tr" else ".") for c in df.index])
        ax.set_xlabel("k"); ax.set_ylabel(plab)
        ax.set_title(f"({'bc'[m == 'enlr']}) {NAME[lang][m]}: {T['inner']}", fontsize=6.6)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(w_pad=0.8)
    save(fig, "final_k_hp", lang)


# ----------------------------------------------------------------------------- 5. Özellik önemi
def fig_importance(lang, T, ds="golub", top=12):
    p = RES / f"interpret_{ds}_genes.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.2))
    for ax, m in zip(axs, MODELS):
        d = df[df.model == m].sort_values("perm_importance", ascending=False).head(top).iloc[::-1]
        lab = d.symbol.fillna(d.feature).astype(str).values
        col = [C_AML if z > 0 else C_ALL for z in d.z_AML_minus_ALL]
        ax.barh(range(len(d)), d.perm_importance, xerr=d.perm_std, color=col, height=0.62, error_kw=dict(lw=0.5, ecolor="#52514e"))
        ax.set_yticks(range(len(d))); ax.set_yticklabels(lab, fontsize=6)
        ax.set_title(f"({'abc'[MODELS.index(m)]}) {NAME[lang][m]}"); ax.grid(axis="x"); ax.set_axisbelow(True)
        ax.locator_params(axis="x", nbins=4)
        ax.set_xlabel(T["imp"] + (f" – {T['hinge']}" if m == "svm" else f" – {T['logloss']}"), fontsize=6)
    from matplotlib.patches import Patch
    axs[2].legend(handles=[Patch(color=C_AML, label=T["up_aml"]), Patch(color=C_ALL, label=T["up_all"])], frameon=False, loc="lower right")
    fig.tight_layout(w_pad=0.8)
    save(fig, f"final_importance_{ds}" if ds != "golub" else "final_importance", lang)


# ----------------------------------------------------------------------------- 6. Kayıp eğrileri
def fig_loss(lang, T):
    p = RES / "loss_curves.json"
    mlp = nested("golub_mlp")
    if not p.exists() and mlp is None:
        return
    fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 1.8))
    if p.exists():
        d = json.loads(p.read_text())["validation"]
        for ax, m in zip(axs[:3], MODELS):
            if m not in d:
                continue
            v = d[m]; x = np.arange(len(v["values"]))
            ax.plot(x, v["train_mean"], color=MC[m], ls="--", marker="o", ms=2.5, label=T["train"])
            ax.plot(x, v["val_mean"], color=MC[m], ls="-", marker="o", ms=2.5, label=T["val"])
            ax.fill_between(x, np.array(v["val_mean"]) - v["val_std"], np.array(v["val_mean"]) + v["val_std"], color=MC[m], alpha=0.13, linewidth=0)
            ax.set_xticks(x[::2]); ax.set_xticklabels([f"{a:g}" for a in v["values"]][::2], rotation=40, ha="right")
            ax.set_xlabel(T["C"] if m != "rf" else T["leaf"]); ax.set_ylabel(T["hinge"] if m == "svm" else T["logloss"])
            ax.set_title(f"({'abc'[MODELS.index(m)]}) {NAME[lang][m]}"); ax.grid(True); ax.set_axisbelow(True)
            ax.legend(frameon=False)
    if mlp is not None:
        ax = axs[3]
        n = max(len(d["train_loss"]) for d in mlp["folds"])
        TR, VA = np.full((25, n), np.nan), np.full((25, n), np.nan)
        for i, d in enumerate(mlp["folds"]):
            TR[i, :len(d["train_loss"])] = d["train_loss"]; VA[i, :len(d["val_loss"])] = d["val_loss"]
            ax.plot(d["val_loss"], color=MC["mlp"], lw=0.3, alpha=0.35)
        cnt = np.sum(~np.isnan(VA), 0); keep = cnt >= 5
        ax.plot(np.arange(n)[keep], np.nanmedian(TR, 0)[keep], color="#2b2b2a", ls="--", lw=1, label=T["train"])
        ax.plot(np.arange(n)[keep], np.nanmedian(VA, 0)[keep], color=MC["mlp"], lw=1.4, label=T["val"])
        ax.set_xlabel(T["epoch"]); ax.set_ylabel(T["loss"]); ax.set_title("(d) MLP"); ax.grid(True); ax.set_axisbelow(True)
        ax.set_ylim(0, 1.2); ax.legend(frameon=False)
    fig.tight_layout(w_pad=0.7)
    save(fig, "final_loss_curves", lang)


# ----------------------------------------------------------------------------- 7. Ön işleme ablasyonu
VARIANT_NAME = {
    "en": {"clip20": "clip at 20", "no_varfilt": "no variation filter", "no_log": "no log$_2$", "impute_mean": "log + mean imputation (module)",
           "impute_median": "log + median imputation", "impute_knn": "log + KNN imputation", "minmax": "min-max scaling",
           "no_scale": "no scaling", "pca": "PCA instead of filter", "no_class_weight": "no class weights", "smote": "SMOTE (train folds)"},
    "tr": {"clip20": "alt eşik 20", "no_varfilt": "varyasyon filtresi yok", "no_log": "log$_2$ yok", "impute_mean": "log + ortalama ile doldurma (modül)",
           "impute_median": "log + medyan ile doldurma", "impute_knn": "log + KNN ile doldurma", "minmax": "min-max ölçekleme",
           "no_scale": "ölçekleme yok", "pca": "filtre yerine PCA", "no_class_weight": "sınıf ağırlığı yok", "smote": "SMOTE (eğitim katları)"}}


def fig_prep(lang, T):
    vs = [v for v in VARIANT_NAME["en"] if all(nested(f"golub_{m}_{v}") for m in MODELS)]
    if not vs:
        return
    fig, ax = plt.subplots(figsize=(COL_W, 0.25 * len(vs) + 0.7))
    for i, v in enumerate(vs[::-1]):
        for j, m in enumerate(MODELS):
            d = fold_matrix(nested(f"golub_{m}_{v}"), "balanced_accuracy") - fold_matrix(nested(f"golub_{m}"), "balanced_accuracy")
            ax.barh(i + (1 - j) * 0.26, d.mean(), height=0.24, color=MC[m], label=NAME[lang][m] if i == 0 else None)
    ax.axvline(0, color="#52514e", lw=0.6)
    ax.set_yticks(range(len(vs))); ax.set_yticklabels([VARIANT_NAME[lang][v] for v in vs[::-1]])
    ax.set_xlabel(T["delta"]); ax.grid(axis="x"); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.4, 1.0), columnspacing=1)
    fig.tight_layout()
    save(fig, "final_prep_ablation", lang)


# ----------------------------------------------------------------------------- 9. Rapor için bileşik şekiller
def _fmt(v, lang, nd=3):
    return f"{v:.{nd}f}".replace(".", "," if lang == "tr" else ".")


def fig_main(lang, T):
    """Ana sonuç şekli: (a,b) dış kat dengeli doğruluk dağılımları, (c) ROC, (d) PR (Golub, iç içe CV)."""
    fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 1.95), gridspec_kw={"width_ratios": [1.15, 1.15, 1, 1]})
    rng = np.random.default_rng(0)
    for ax, ds in zip(axs[:2], ("golub", "gse13159")):
        ms = models_for(ds)
        for i, m in enumerate(ms):
            x = fold_matrix(nested(f"{ds}_{m}"), "balanced_accuracy")
            ax.boxplot(x, positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=MC[m] + "33", edgecolor=MC[m], linewidth=0.7),
                       medianprops=dict(color=MC[m], linewidth=1.2), whiskerprops=dict(color=MC[m], linewidth=0.7),
                       capprops=dict(color=MC[m], linewidth=0.7))
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(x)), x, s=3.5, color=MC[m], alpha=0.75, linewidths=0, zorder=3)
            ax.scatter([i], [x.mean()], marker="D", s=10, color="white", edgecolors="#2b2b2a", linewidths=0.6, zorder=4)
            fx = fixed_metric(ds, m, "balanced_accuracy")
            if fx is not None:
                ax.scatter([i + 0.37], [fx], marker="*", s=20, color="#2b2b2a", linewidths=0, zorder=5)
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([NAME[lang][m] for m in ms], rotation=40, ha="right", fontsize=6)
        ax.set_title(f"({'ab'[ds != 'golub']}) {T['golub'] if ds == 'golub' else T['gse']}: {T['bacc'].lower()}", fontsize=6.8)
        ax.grid(axis="y"); ax.set_axisbelow(True)
        ax.set_ylim((0.72, 1.012) if ds == "golub" else (0.925, 1.002))
    axs[0].text(0.02, 0.03, f"◇ {'ortalama' if lang == 'tr' else 'mean'}  ★ {T['fixed_gen']}", transform=axs[0].transAxes, fontsize=5.6)
    grid = np.linspace(0, 1, 201)
    for m in [x for x in models_for("golub")]:
        res = nested(f"golub_{m}")
        tprs, precs = [], []
        for o in per_repeat(res):
            f, t, _ = roc_curve(o["y"], o["s"]); tprs.append(np.interp(grid, f, t)); tprs[-1][0] = 0
            p, r, _ = precision_recall_curve(o["y"], o["s"]); precs.append(np.interp(grid, r[::-1], p[::-1]))
        axs[2].plot(grid, np.mean(tprs, 0), color=MC[m], ls=LS[m], lw=1.1, label=f"{NAME[lang][m]} {_fmt(fold_matrix(res, 'roc_auc').mean(), lang)}")
        axs[3].plot(grid, np.mean(precs, 0), color=MC[m], ls=LS[m], lw=1.1, label=f"{NAME[lang][m]} {_fmt(fold_matrix(res, 'pr_auc').mean(), lang)}")
    axs[2].set_xlabel(T["fpr"]); axs[2].set_ylabel(T["tpr"], labelpad=1); axs[2].set_xlim(-0.01, 0.42); axs[2].set_ylim(0.5, 1.01)
    axs[3].set_xlabel(T["rec"]); axs[3].set_ylabel(T["prec"], labelpad=1); axs[3].set_xlim(0.5, 1.005); axs[3].set_ylim(0.5, 1.01)
    axs[2].set_title(f"(c) Golub ROC ({T['cv']}; AUC)", fontsize=6.8); axs[3].set_title(f"(d) Golub PR ({T['cv']}; AP)", fontsize=6.8)
    for ax in axs[2:]:
        ax.grid(True); ax.set_axisbelow(True)
        ax.legend(loc="lower right" if ax is axs[2] else "lower left", frameon=False, handlelength=2.2, fontsize=5.6, labelspacing=0.25)
    fig.tight_layout(w_pad=0.5)
    save(fig, "final_main", lang)


def fig_abl(lang, T):
    """(a) k – performans, (b) hiperparametre duyarlılığı (DVM), (c) permütasyon önemi, (d) MLP kayıp eğrileri."""
    fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 2.0), gridspec_kw={"width_ratios": [1.2, 0.95, 1.05, 0.95]})
    ax = axs[0]
    for m in MODELS:
        xs, mu, lo, hi = [], [], [], []
        for i, k in enumerate(K_CURVE):
            r = nested(f"golub_{m}_k{k}")
            if r is None:
                continue
            a, _, l, h = corrected_ci(fold_matrix(r, "balanced_accuracy"), 4, 1)
            xs.append(i); mu.append(a); lo.append(l); hi.append(h)
        if xs:
            off = (MODELS.index(m) - 1) * 0.13
            ax.errorbar(np.array(xs) + off, mu, yerr=[np.array(mu) - lo, np.array(hi) - mu], color=MC[m], marker=MK[m], ms=2.8,
                        ls=LS[m], lw=1, elinewidth=0.45, capsize=1.3, label=NAME[lang][m])
    ax.set_xticks(range(len(K_CURVE))); ax.set_xticklabels([str(k) if k != "all" else T["all"] for k in K_CURVE], rotation=45, ha="right", fontsize=5.8)
    ax.set_xlabel(T["k"]); ax.set_ylabel(T["bacc"], labelpad=1); ax.set_title("(a) " + ("k – performans" if lang == "tr" else "k vs. performance"), fontsize=6.8)
    ax.grid(axis="y"); ax.set_axisbelow(True); ax.set_ylim(0.8, 1.004)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, loc="lower center", ncols=3, handlelength=2.2, columnspacing=0.7, fontsize=5.8)
    ax = axs[1]
    res = nested("golub_svm")
    P = [json.loads(q) for q in res["folds"][0]["grid_params"]]
    S = np.mean([d["grid_mean_bacc"] for d in res["folds"]], 0)
    df = pd.DataFrame(P).assign(score=S).groupby(["clf__C", "select__k"]).score.mean().unstack()
    ax.imshow(df.values, cmap="Blues", vmin=min(0.8, df.values.min()), vmax=1.0, aspect="auto", origin="lower")
    for a in range(df.shape[0]):
        for b in range(df.shape[1]):
            v = df.values[a, b]
            ax.text(b, a, _fmt(v, lang, 2), ha="center", va="center", fontsize=5.6, color="white" if v > 0.93 else "#2b2b2a")
    ax.set_xticks(range(df.shape[1])); ax.set_xticklabels(df.columns, fontsize=5.8)
    ax.set_yticks(range(df.shape[0])); ax.set_yticklabels([f"{c:g}".replace(".", "," if lang == "tr" else ".") for c in df.index], fontsize=5.8)
    ax.set_xlabel("k"); ax.set_ylabel("C", labelpad=1); ax.tick_params(length=0)
    ax.set_title(f"(b) {NAME[lang]['svm']}: " + ("iç CV deng. doğr." if lang == "tr" else "inner-CV bal. acc."), fontsize=6.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax = axs[2]
    p = RES / "interpret_golub_genes.csv"
    if p.exists():
        df = pd.read_csv(p)
        df["gene"] = df.symbol.fillna(df.feature).astype(str)
        df["rel"] = df.groupby("model").perm_importance.transform(lambda x: x / x.max())
        top = df.groupby("gene").rel.sum().sort_values(ascending=False).head(11).index[::-1]
        for j, m in enumerate(MODELS):
            d = df[df.model == m].drop_duplicates("gene").set_index("gene").reindex(top)
            ax.scatter(d.rel, np.arange(len(top)) + (j - 1) * 0.2, s=11, color=MC[m], marker=MK[m], linewidths=0, label=NAME[lang][m], zorder=3)
        dirs = df.drop_duplicates("gene").set_index("gene").z_AML_minus_ALL.reindex(top)
        ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=5.8)
        for tick, z in zip(ax.get_yticklabels(), dirs):
            tick.set_color(C_AML if z > 0 else C_ALL)
        ax.set_xlim(-0.04, 1.06); ax.grid(axis="x"); ax.set_axisbelow(True)
        ax.set_xlabel("göreli permütasyon önemi" if lang == "tr" else "relative permutation importance", fontsize=6)
        ax.set_title("(c) " + ("En önemli genler" if lang == "tr" else "Top genes"), fontsize=6.8)
        ax.legend(frameon=False, fontsize=5.4, loc="lower right", handletextpad=0.1, labelspacing=0.2)
    ax = axs[3]
    mlp = nested("golub_mlp")
    if mlp is not None:
        n = max(len(d["train_loss"]) for d in mlp["folds"])
        TR, VA = np.full((25, n), np.nan), np.full((25, n), np.nan)
        for i, d in enumerate(mlp["folds"]):
            TR[i, :len(d["train_loss"])] = d["train_loss"]; VA[i, :len(d["val_loss"])] = d["val_loss"]
            ax.plot(d["val_loss"], color=MC["mlp"], lw=0.3, alpha=0.3)
        keep = np.sum(~np.isnan(VA), 0) >= 5
        ax.plot(np.arange(n)[keep], np.nanmedian(TR, 0)[keep], color="#2b2b2a", ls="--", lw=1, label=T["train"])
        ax.plot(np.arange(n)[keep], np.nanmedian(VA, 0)[keep], color=MC["mlp"], lw=1.4, label=T["val"])
        be = np.median([d["best_epoch"] for d in mlp["folds"]])
        ax.axvline(be, color="#8a8985", lw=0.6, ls=":")
        ax.set_xlabel(T["epoch"]); ax.set_ylabel(T["loss"], labelpad=1); ax.set_ylim(0, 1.0); ax.set_xlim(0, min(n, 120))
        ax.set_title("(d) MLP: " + ("kayıp eğrileri" if lang == "tr" else "loss curves"), fontsize=6.8)
        ax.grid(True); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=5.8)
    fig.tight_layout(w_pad=0.5)
    save(fig, "final_ablation", lang)


# ----------------------------------------------------------------------------- 8. Güncellenmiş EDA özeti
def fig_eda(lang, T):
    from sklearn.decomposition import PCA
    from data_final import golub_arrays, gse_arrays
    from sklearn.preprocessing import StandardScaler
    from ml_core import VariationFilter
    # ara rapordaki EDA ile aynı hesap: Golub'da varyasyon filtresinden geçen problar, GSE13159'da en değişken 5.000 prob; z-skor
    Xg, yg, is_tr, _, _ = golub_arrays()
    Xc = np.clip(Xg, 100, 16000)
    Zg = StandardScaler().fit_transform(np.log2(VariationFilter().fit(Xc).transform(Xc)))
    pg = PCA(2, random_state=42).fit(Zg); Sg = pg.transform(Zg)
    Xs, ys, _, _ = gse_arrays()
    top = np.argsort(-Xs.var(0, ddof=1), kind="stable")[:5000]
    Zs = StandardScaler().fit_transform(Xs[:, top])
    ps = PCA(2, random_state=42).fit(Zs); Ss = ps.transform(Zs)
    fig, axs = plt.subplots(1, 3, figsize=(COL_W, 1.55), gridspec_kw={"width_ratios": [0.8, 1, 1]})
    ax = axs[0]
    groups = [(T["train"], yg[is_tr]), (T["test_s"], yg[~is_tr]), ("GSE", ys)]
    for i, (lab, yy) in enumerate(groups):
        fr = np.mean(yy == 0)
        ax.bar(i, fr, color=C_ALL, width=0.62); ax.bar(i, 1 - fr, bottom=fr, color=C_AML, width=0.62)
        ax.text(i, fr / 2, f"{int((yy == 0).sum())}", ha="center", va="center", color="white", fontsize=5.6)
        ax.text(i, fr + (1 - fr) / 2, f"{int((yy == 1).sum())}", ha="center", va="center", color="white", fontsize=5.6)
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups], fontsize=5.8)
    ax.set_yticks([0, 0.5, 1]); ax.set_title("(a)"); ax.set_ylabel("ALL / AML " + ("oranı" if lang == "tr" else "fraction"))
    ax = axs[1]
    for cls, col in ((0, C_ALL), (1, C_AML)):
        for tr_flag, mk in ((True, "o"), (False, "^")):
            sel = (yg == cls) & (is_tr == tr_flag)
            ax.scatter(Sg[sel, 0], Sg[sel, 1], s=7, color=col, marker=mk, linewidths=0.3, edgecolors="white",
                       label=f"{'ALL' if cls == 0 else 'AML'} {T['train'] if tr_flag else T['test_s']}")
    ev = pg.explained_variance_ratio_ * 100
    pc = "BB" if lang == "tr" else "PC"
    ax.set_xlabel(f"{pc}1 (%{ev[0]:.0f})" if lang == "tr" else f"{pc}1 ({ev[0]:.0f}%)"); ax.set_ylabel(f"{pc}2", labelpad=0)
    ax.set_title("(b) Golub"); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(frameon=False, fontsize=4.6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, handletextpad=0.1, columnspacing=0.4, borderaxespad=0)
    ax = axs[2]
    rng = np.random.default_rng(0); o = rng.permutation(len(ys))
    ax.scatter(Ss[o, 0], Ss[o, 1], s=1.6, c=np.where(ys[o] == 0, C_ALL, C_AML), linewidths=0, alpha=0.7)
    ev = ps.explained_variance_ratio_ * 100
    ax.set_xlabel(f"{pc}1 (%{ev[0]:.0f})" if lang == "tr" else f"{pc}1 ({ev[0]:.0f}%)"); ax.set_ylabel(f"{pc}2", labelpad=0)
    ax.set_title("(c) GSE13159"); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(w_pad=0.5)
    save(fig, "final_eda", lang)


if __name__ == "__main__":
    for lang, T in L.items():
        fig_eda(lang, T)
        fig_main(lang, T)
        fig_abl(lang, T)
        fig_cv_box(lang, T)
        fig_roc_pr(lang, T)
        fig_cm(lang, T)
        fig_k_hp(lang, T)
        fig_importance(lang, T)
        fig_loss(lang, T)
        fig_prep(lang, T)
        if models_for("gse13159"):
            fig_roc_pr(lang, T, "gse13159", "final_roc_pr_gse")
            fig_cm(lang, T, "gse13159", "final_confusion_gse")
            fig_importance(lang, T, "gse13159")
    print("şekiller yazıldı")
