"""Golub (ana veri seti) deneyleri — F1, F2.

(a) Modüldeki sabit 38/34 bölme: hiperparametreler yalnızca 38 eğitim örneğinde iç CV ile seçilir,
    34 bağımsız test örneği model seçimi bittikten sonra bir kez kullanılır.
(b) 72 örnekte 5x tekrarlı 5-kat iç içe (nested) katmanlı CV; iç döngü 5-kat ızgara araması.
Ek: modül taban çizgisi (ham veri + karar ağacı) ve aynı protokolle ayarlanmış karar ağacı.

Kullanım:  python run_golub.py            # hepsi
           python run_golub.py fixed      # yalnızca (a)
           python run_golub.py nested     # yalnızca (b)
"""
import json
import sys

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from config import SEED
from data_final import golub_arrays
from ml_core import (MODELS, RES, _jsonable, compute_metrics, fit_fixed_split, mcnemar_exact, nested_cv)

X, y, is_tr, probes, genes = golub_arrays()
what = sys.argv[1] if len(sys.argv) > 1 else "all"

if what in ("all", "fixed"):
    Xtr, ytr, Xte, yte = X[is_tr], y[is_tr], X[~is_tr], y[~is_tr]
    out = {}
    # --- Modül taban çizgisi (rehber Bölüm 2): call sütunları atılmış ham ifade, ALL=0/AML=1,
    #     INF değerler sütun ortalamasıyla doldurulur, karar ağacı, Accuracy.
    Xm_tr, Xm_te = Xtr.copy(), Xte.copy()
    n_inf = int((~np.isfinite(Xm_tr)).sum() + (~np.isfinite(Xm_te)).sum())
    col_mean = np.nanmean(np.where(np.isfinite(Xm_tr), Xm_tr, np.nan), axis=0)       # yalnızca eğitimden
    for A in (Xm_tr, Xm_te):
        bad = ~np.isfinite(A)
        A[bad] = np.take(col_mean, np.where(bad)[1])
    accs = []
    for sd in range(SEED, SEED + 5):
        dt = DecisionTreeClassifier(random_state=sd).fit(Xm_tr, ytr)
        accs.append(accuracy_score(yte, dt.predict(Xm_te)))
        if sd == SEED:
            pred = dt.predict(Xm_te)
            m = compute_metrics(yte, pred, dt.predict_proba(Xm_te)[:, 1])
            out["module_dt"] = {"metrics": m, "pred": pred, "y_true": yte, "n_inf_raw": n_inf,
                                "depth": int(dt.get_depth()), "n_leaves": int(dt.get_n_leaves()),
                                "root_gene": str(probes[dt.tree_.feature[0]])}
    out["module_dt"]["acc_5seeds"] = accs
    # --- Sızıntısız pipeline ile 3 ML yöntemi (+ aynı protokolle karar ağacı)
    for model in MODELS + ["dt"]:
        best, r = fit_fixed_split(Xtr, ytr, Xte, yte, model)
        out[model] = r
        print(model, {k: round(v, 3) for k, v in r["metrics"].items() if isinstance(v, float)}, r["best_params"], flush=True)
    # --- Eşli karşılaştırma: kesin McNemar testi (34 test örneği)
    out["mcnemar"] = {}
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            bb, cc, p = mcnemar_exact(yte, np.asarray(out[a]["pred"]), np.asarray(out[b]["pred"]))
            out["mcnemar"][f"{a}_vs_{b}"] = {"a_only_correct": bb, "b_only_correct": cc, "p": p}
    out["test_patients_misclassified"] = {m: np.where(np.asarray(out[m]["pred"]) != yte)[0] for m in MODELS}
    (RES / "fixed_golub.json").write_text(json.dumps(out, default=_jsonable))

if what in ("all", "nested"):
    for model in MODELS + ["dt"]:
        nested_cv(X, y, model, "golub")
