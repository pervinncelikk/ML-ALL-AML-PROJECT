"""Model yorumlanabilirliği: (1) 25 dış katta gen seçim kararlılığı, (2) sabit bölmede eğitilen nihai modeller
için bağımsız test setinde permütasyon önemi, (3) literatür ve veri setleri arası karşılaştırma.

Permütasyon önemi = bir genin test değerleri örnekler arasında karıştırıldığında modelin kendi kaybındaki
ortalama artış (lojistik regresyon ve rastgele orman: log-kayıp; SVM: menteşe kaybı). Ön işleme adımları
sütun bazlı olduğundan karıştırma, dönüştürülmüş öznitelik matrisinde yapılır (ham sütunu karıştırmaya denktir).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import hinge_loss, log_loss
from sklearn.model_selection import train_test_split

from config import SEED, TAB
from data_gse13159 import find, read_gpl_annotation
from ml_core import MODELS, RES, _jsonable, load_nested, make_pipeline, selected_features

N_PERM = 30


def model_loss(clf, Z, y):
    if hasattr(clf, "predict_proba"):
        return log_loss(y, np.clip(clf.predict_proba(Z)[:, 1], 1e-6, 1 - 1e-6), labels=[0, 1])
    return hinge_loss(y, clf.decision_function(Z), labels=[0, 1])


def permutation_importance(pipe, Xte, yte, n_features, seed=SEED):
    pre, clf = pipe[:-1], pipe.named_steps["clf"]
    Z = pre.transform(Xte)
    idx = selected_features(pipe, n_features)
    base = model_loss(clf, Z, yte)
    rng = np.random.default_rng(seed)
    imp = np.zeros((Z.shape[1], N_PERM))
    for j in range(Z.shape[1]):
        col = Z[:, j].copy()
        for r in range(N_PERM):
            Z[:, j] = rng.permutation(col)
            imp[j, r] = model_loss(clf, Z, yte) - base
        Z[:, j] = col
    return idx, imp.mean(1), imp.std(1), base


def run(dataset):
    if dataset == "golub":
        from data_final import golub_arrays
        X, y, is_tr, feats, genes = golub_arrays()
        tr, te = np.where(is_tr)[0], np.where(~is_tr)[0]
        sym = read_gpl_annotation((find("GPL80*") or Path("GPL80"))).reindex(feats)
        desc = genes.description.reindex(feats)
    else:
        from data_final import gse_arrays
        X, y, feats, _ = gse_arrays()
        tr, te = train_test_split(np.arange(len(y)), train_size=38 / 72, stratify=y, random_state=SEED)
        sym = read_gpl_annotation((find("GPL570*") or Path("GPL570"))).reindex(feats)
        desc = pd.Series("", index=feats)
    fixed = json.loads((RES / f"fixed_{dataset}.json").read_text())
    out, tables = {}, []
    for model in MODELS:
        # (1) seçim kararlılığı
        folds = load_nested(f"{dataset}_{model}")["folds"]
        freq_in, freq_nz, wsum = np.zeros(len(feats)), np.zeros(len(feats)), np.zeros(len(feats))
        for d in folds:
            s, w = np.asarray(d["selected"]), np.asarray(d["weights"], float)
            freq_in[s] += 1
            freq_nz[s[w != 0]] += 1
            wsum[s] += w
        # (2) nihai model (sabit bölmenin eğitim kısmı) + test setinde permütasyon önemi
        pipe = make_pipeline(model, dataset, SEED).set_params(**fixed[model]["best_params"]).fit(X[tr], y[tr])
        idx, pm, ps, base = permutation_importance(pipe, X[te], y[te], len(feats))
        clf = pipe.named_steps["clf"]
        Ztr, ytr = pipe[:-1].transform(X[tr]), y[tr]          # yön: eğitimde AML - ALL ortalama farkı (z-skor)
        w = np.ravel(clf.coef_) if hasattr(clf, "coef_") else clf.feature_importances_
        df = pd.DataFrame({"feature": feats[idx], "symbol": sym.values[idx], "description": desc.values[idx],
                           "model": model, "weight": w, "perm_importance": pm, "perm_std": ps,
                           "sel_freq_25": freq_in[idx] / len(folds), "nonzero_freq_25": freq_nz[idx] / len(folds),
                           "z_AML_minus_ALL": Ztr[ytr == 1].mean(0) - Ztr[ytr == 0].mean(0)})
        df = df.sort_values("perm_importance", ascending=False)
        tables.append(df)
        stable = feats[freq_nz == len(folds)]
        out[model] = {"n_input_final": int(len(idx)), "n_nonzero_final": int((w != 0).sum()), "base_loss": float(base),
                      "n_perm_positive": int((pm > 2 * ps / np.sqrt(N_PERM)).sum()),
                      "top10_perm": df.head(10)[["feature", "symbol", "perm_importance"]].to_dict("records"),
                      "n_selected_all25": int((freq_in == len(folds)).sum()), "n_nonzero_all25": int(len(stable)),
                      "n_selected_any": int((freq_in > 0).sum()),
                      "stable_symbols": sorted({str(s) for s in sym.reindex(stable).dropna()}),
                      "freq_in": {str(f): int(c) for f, c in zip(feats[freq_in > 0], freq_in[freq_in > 0])}}
    pd.concat(tables).to_csv(TAB / "final" / f"interpret_{dataset}_genes.csv", index=False)
    # modeller arası örtüşme: en az 20/25 katta kullanılan genler
    core = {m: {f for f, c in out[m]["freq_in"].items() if c >= 20} for m in MODELS}
    out["core20_sizes"] = {m: len(v) for m, v in core.items()}
    out["core20_common_all3"] = sorted(set.intersection(*core.values()))
    out["core20_common_symbols"] = sorted({str(s) for s in sym.reindex(out["core20_common_all3"]).dropna()})
    for m in MODELS:
        out[m].pop("freq_in")
    return out


if __name__ == "__main__":
    res = {}
    for ds in (sys.argv[1:] or ["golub", "gse13159"]):
        res[ds] = run(ds)
        print(ds, {m: (res[ds][m]["n_input_final"], res[ds][m]["n_nonzero_final"], res[ds][m]["n_nonzero_all25"]) for m in MODELS},
              res[ds]["core20_sizes"], res[ds]["core20_common_symbols"][:40], flush=True)
    if "golub" in res and "gse13159" in res:      # veri setleri arası: çekirdek gen sembollerinin kesişimi
        a, b = set(res["golub"]["core20_common_symbols"]), set(res["gse13159"]["core20_common_symbols"])
        res["cross"] = {"golub_core": len(a), "gse_core": len(b), "common": sorted(a & b)}
    p = RES / "interpret.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(res)
    p.write_text(json.dumps(old, indent=1, default=_jsonable))
