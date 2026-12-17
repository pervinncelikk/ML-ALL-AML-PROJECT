"""Final deney sonuçlarının özeti: metrik tabloları (ortalama ± std, %95 Gİ), istatistiksel testler,
araştırma sorularının (AS1-AS3) sayısal yanıtları. Çıktılar results/tables/final/ altına yazılır;
rapordaki sayılar buradan (final_numbers.json -> report/numbers_final.tex) gelir.
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from ml_core import (METRICS, MODELS, RES, _jsonable, corrected_ci, corrected_ttest, fold_matrix, holm, load_nested)

NUM = {}
ALL_MODELS = MODELS + ["dt", "mlp", "tabpfn"]
N = {"golub": 72, "gse13159": 1292}


def have(tag):
    p = RES / f"nested_{tag}.json"
    return p.exists() and len(json.loads(p.read_text())["folds"]) == 25


def summarize_nested(dataset):
    rows = []
    for m in ALL_MODELS:
        if not have(f"{dataset}_{m}"):
            continue
        res = load_nested(f"{dataset}_{m}")
        row = {"dataset": dataset, "model": m}
        for k in METRICS:
            mean, sd, lo, hi = corrected_ci(fold_matrix(res, k), n_train=4, n_test=1)   # 5-kat: n_test/n_train = 1/4
            row.update({f"{k}_mean": mean, f"{k}_std": sd, f"{k}_lo": lo, f"{k}_hi": hi})
            NUM[f"{dataset}_{m}_cv_{k}"] = {"mean": mean, "std": sd, "lo": lo, "hi": hi}
        f = res["folds"]
        cm = np.sum([[d["metrics"][c] for c in ("tn", "fp", "fn", "tp")] for d in f], axis=0)
        row.update(dict(zip(("tn", "fp", "fn", "tp"), cm.tolist())))
        row["t_search_s"] = float(np.mean([d["t_search_s"] for d in f]))
        row["t_refit_s"] = float(np.mean([d["t_refit_s"] for d in f]))
        row["t_predict_ms"] = float(np.mean([d["t_predict_s"] for d in f]) * 1e3)
        row["train_auc_mean"] = float(np.mean([d["train_score_auc"] for d in f]))
        NUM[f"{dataset}_{m}_cv_cm"] = cm.tolist()
        NUM[f"{dataset}_{m}_time"] = {k: row[k] for k in ("t_search_s", "t_refit_s", "t_predict_ms")}
        # seçilen hiperparametrelerin dağılımı (25 dış kat)
        bp = pd.Series([json.dumps(d["best_params"], sort_keys=True) for d in f]).value_counts()
        NUM[f"{dataset}_{m}_best_params_mode"] = {"params": json.loads(bp.index[0]), "count": int(bp.iloc[0])}
        ks = [d["best_params"].get("select__k") for d in f]
        NUM[f"{dataset}_{m}_k_counts"] = pd.Series(ks).value_counts().sort_index().to_dict()
        # tekrar (seed) bazında ortalamalar
        rep = pd.DataFrame({"r": [d["repeat"] for d in f], "b": [d["metrics"]["balanced_accuracy"] for d in f]}).groupby("r").b.mean()
        NUM[f"{dataset}_{m}_cv_bacc_by_seed"] = rep.round(4).tolist()
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"summary_nested_{dataset}.csv", index=False)
    return df


def tests(dataset, models, key):
    """AS1: Friedman + Holm düzeltmeli Wilcoxon (ara raporda duyurulan plan) ve katların bağımlılığını
    hesaba katan düzeltilmiş yeniden örnekleme t-testi (Nadeau-Bengio)."""
    out = {}
    for metric in ("balanced_accuracy", "roc_auc", "accuracy"):
        M = {m: fold_matrix(load_nested(f"{dataset}_{m}"), metric) for m in models}
        if len(models) >= 3:
            try:
                chi, p = stats.friedmanchisquare(*[M[m] for m in models])
            except ValueError:
                chi, p = 0.0, 1.0
            out[f"{metric}_friedman"] = {"chi2": float(chi), "p": float(p)}
        pairs = list(combinations(models, 2))
        pw, pt, tt = [], [], []
        for a, b in pairs:
            d = M[a] - M[b]
            pw.append(1.0 if np.allclose(d, 0) else float(stats.wilcoxon(M[a], M[b], zero_method="wilcox").pvalue))
            t, p = corrected_ttest(M[a], M[b], n_train=4, n_test=1)
            tt.append(t); pt.append(p)
        hw, ht = holm(pw), holm(pt)
        for i, (a, b) in enumerate(pairs):
            out[f"{metric}_{a}_vs_{b}"] = {"mean_diff": float((M[a] - M[b]).mean()), "wilcoxon_p": pw[i],
                                           "wilcoxon_p_holm": float(hw[i]), "corr_t": tt[i], "corr_t_p": pt[i],
                                           "corr_t_p_holm": float(ht[i])}
    NUM[key] = out
    return out


def fixed(dataset):
    p = RES / f"fixed_{dataset}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    for m in ("mlp", "tabpfn"):
        q = RES / f"fixed_{dataset}_{m}.json"
        if q.exists():
            d[m] = json.loads(q.read_text())
    rows = []
    for m in ["module_dt"] + ALL_MODELS:
        if m not in d:
            continue
        row = {"dataset": dataset, "model": m, **{k: d[m]["metrics"][k] for k in METRICS + ["tn", "fp", "fn", "tp"]}}
        for k in METRICS:
            if "ci" in d[m]:
                row[f"{k}_lo"], row[f"{k}_hi"] = d[m]["ci"][k]
        row["best_params"] = json.dumps(d[m].get("best_params", {}), sort_keys=True)
        NUM[f"{dataset}_{m}_fixed"] = {k: row[k] for k in row if k not in ("dataset", "model")}
        rows.append(row)
    pd.DataFrame(rows).to_csv(RES / f"summary_fixed_{dataset}.csv", index=False)
    NUM[f"{dataset}_fixed_mcnemar"] = d.get("mcnemar", {})
    if dataset == "golub":
        NUM["golub_module_dt_extra"] = {k: d["module_dt"][k] for k in ("n_inf_raw", "depth", "n_leaves", "root_gene", "acc_5seeds")}
        NUM["golub_fixed_misclassified_idx"] = d["test_patients_misclassified"]
    else:
        NUM["gse13159_fixed_n"] = {"train": d["n_train"], "test": d["n_test"]}
    return d


def as2(dataset):
    """AS2: sabit bölme sonucu, iç içe CV kat dağılımının %95 aralığında mı?"""
    out = {}
    for m in ALL_MODELS:
        if f"{dataset}_{m}_fixed" not in NUM or not have(f"{dataset}_{m}"):
            continue
        for metric in ("balanced_accuracy", "accuracy", "roc_auc"):
            x = fold_matrix(load_nested(f"{dataset}_{m}"), metric)
            lo, hi = np.percentile(x, [2.5, 97.5])
            v = NUM[f"{dataset}_{m}_fixed"][metric]
            ci = NUM[f"{dataset}_{m}_cv_{metric}"]
            out[f"{m}_{metric}"] = {"fixed": v, "cv_mean": float(x.mean()), "pct_lo": float(lo), "pct_hi": float(hi),
                                    "inside_pct": bool(lo <= v <= hi), "inside_corr_ci": bool(ci["lo"] <= v <= ci["hi"]),
                                    "diff": float(v - x.mean())}
    NUM[f"{dataset}_as2"] = out


def golub_errors_by_source():
    """Hatalar merkez/doku bilgisine göre (ara rapordaki batch bulgusunun modellemeye etkisi).
    Eğitim setinde AML yalnız CALGB, ALL yalnız DFCI merkezindendir; testte St. Jude ve CCG de vardır."""
    from config import RAW
    from data_golub import load_golub
    X, y, s, _, _, _ = load_golub()
    meta = pd.read_csv(RAW / "golub" / "golub_sample_info.csv").set_index("Samples").loc[X.index]
    src, tis, cls = meta.Source.values, meta.BM_PB.values, np.where(y.values == 1, "AML", "ALL")
    seen = (src == "DFCI") & (cls == "ALL") | (src == "CALGB") & (cls == "AML")     # eğitimde görülen merkez-sınıf birleşimi
    te = np.where(s.values == "test")[0]
    fx = json.loads((RES / "fixed_golub.json").read_text())
    out = {"test_n_seen": int(seen[te].sum()), "test_n_unseen": int((~seen[te]).sum()),
           "test_aml_by_source": pd.Series(src[te][cls[te] == "AML"]).value_counts().to_dict()}
    for m in ["module_dt"] + ALL_MODELS:
        d = fx.get(m)
        q = RES / f"fixed_golub_{m}.json"
        if d is None and q.exists():
            d = json.loads(q.read_text())
        if d is None:
            continue
        wrong = np.asarray(d["pred"]) != np.asarray(d["y_true"])
        out[f"{m}_fixed"] = {"err_seen": int(wrong[seen[te]].sum()), "err_unseen": int(wrong[~seen[te]].sum()),
                             "patients": X.index[te][wrong].tolist(),
                             "sources": [f"{src[i]}/{tis[i]}/{cls[i]}" for i in te[wrong]]}
        if have(f"golub_{m}"):                                # iç içe CV: örnek başına hata sıklığı (5 tekrar)
            err = np.zeros(len(y))
            for f in load_nested(f"golub_{m}")["folds"]:
                idx = np.asarray(f["test_idx"])
                err[idx] += np.asarray(f["pred"]) != np.asarray(f["y_true"])
            unseen_te = te[~seen[te]]
            out[f"{m}_cv"] = {"err_rate_unseen_centers": float(err[~seen].sum() / (5 * (~seen).sum())),
                              "err_rate_seen_centers": float(err[seen].sum() / (5 * seen.sum())),
                              "n_unseen": int((~seen).sum()), "n_seen": int(seen.sum()),
                              "always_wrong": X.index[err == 5].tolist(), "ever_wrong": int((err > 0).sum())}
    NUM["golub_errors_by_source"] = out


def gse_errors():
    """GSE13159 duyarlılık analizi (ara rapor B7): hatalar alt tipe, dokuya ve korelasyon aykırılarına göre."""
    from config import PROC, TAB
    meta = pd.read_csv(PROC / "gse13159_allaml_meta.csv", index_col=0)
    qc = pd.read_csv(TAB / "gse_sample_qc.csv", index_col=0).loc[meta.index]
    lo = qc.mean_corr.quantile(.25) - 1.5 * (qc.mean_corr.quantile(.75) - qc.mean_corr.quantile(.25))
    corr_out = (qc.mean_corr < lo).values                                    # EDA'daki 19 korelasyon aykırısı
    pb = meta.characteristics_ch1_0.str.contains("peripheral", case=False).values
    out = {"n_corr_outliers": int(corr_out.sum()), "n_pb": int(pb.sum())}
    for m in ALL_MODELS:
        if not have(f"gse13159_{m}"):
            continue
        err = np.zeros(len(meta))
        for f in load_nested(f"gse13159_{m}")["folds"]:
            idx = np.asarray(f["test_idx"])
            err[idx] += np.asarray(f["pred"]) != np.asarray(f["y_true"])
        rate = err / 5
        by = pd.Series(rate).groupby(meta.mile_class.values).agg(["mean", "size"]).sort_values("mean", ascending=False)
        out[m] = {"err_rate": float(rate.mean()), "err_rate_corr_outliers": float(rate[corr_out].mean()),
                  "err_rate_others": float(rate[~corr_out].mean()), "err_rate_pb": float(rate[pb].mean()),
                  "err_rate_bm": float(rate[~pb].mean()), "n_always_wrong": int((err == 5).sum()),
                  "n_ever_wrong": int((err > 0).sum()),
                  "by_subtype": {k: {"err_rate": float(v["mean"]), "n": int(v["size"])} for k, v in by.iterrows()}}
    NUM["gse13159_errors"] = out


if __name__ == "__main__":
    for ds in ("golub", "gse13159"):
        df = summarize_nested(ds)
        if len(df) == 0:
            continue
        ml = [m for m in MODELS if have(f"{ds}_{m}")]
        if len(ml) == 3:
            tests(ds, ml, f"{ds}_tests_ml")
        allm = [m for m in ALL_MODELS if have(f"{ds}_{m}") and m != "dt"]
        if len(allm) > 3:
            tests(ds, allm, f"{ds}_tests_all")
        fixed(ds)
        as2(ds)
        cols = ["model"] + [f"{k}_mean" for k in METRICS]
        print(ds); print(df[cols].round(3).to_string(index=False))
    golub_errors_by_source()
    from config import PROC, TAB
    if have("gse13159_svm") and (PROC / "gse13159_allaml_meta.csv").exists() and (TAB / "gse_sample_qc.csv").exists():
        gse_errors()                                 # GSE13159 işlenmiş verisi yalnız veri indirildiyse vardır
    (RES / "final_numbers.json").write_text(json.dumps(NUM, indent=1, default=_jsonable))
