"""GSE13159 (benzer açık kaynak veri seti) deneyleri — F3: aynı 3 yöntem, aynı protokol, aynı tablo yapısı.

(a) Sabit bölme: GSE13159'un yayımlanmış bir eğitim/test ayrımı yoktur; Golub'daki 38/34 oranı (%52,8 eğitim)
    korunarak katmanlı tek bir ayırma yapılır (seed = 42). Test kısmı bir kez kullanılır.
(b) 1.292 örnekte 5x tekrarlı 5-kat iç içe CV (iç döngü 5-kat ızgara araması), Golub ile aynı arama uzayı.
"""
import json
import sys

import numpy as np
from sklearn.model_selection import train_test_split

from config import SEED
from data_final import gse_arrays
from ml_core import MODELS, RES, _jsonable, fit_fixed_split, mcnemar_exact, nested_cv

X, y, probes, meta = gse_arrays()
what = sys.argv[1] if len(sys.argv) > 1 else "all"
models = sys.argv[2].split(",") if len(sys.argv) > 2 else MODELS + ["dt"]

if what in ("all", "fixed"):
    idx_tr, idx_te = train_test_split(np.arange(len(y)), train_size=38 / 72, stratify=y, random_state=SEED)
    out = {"n_train": len(idx_tr), "n_test": len(idx_te), "train_idx": idx_tr, "test_idx": idx_te}
    for model in models:
        best, r = fit_fixed_split(X[idx_tr], y[idx_tr], X[idx_te], y[idx_te], model, dataset="gse13159")
        out[model] = r
        print(model, {k: round(v, 3) for k, v in r["metrics"].items() if isinstance(v, float)}, r["best_params"], flush=True)
    out["mcnemar"] = {}
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            if a in out and b in out:
                bb, cc, p = mcnemar_exact(y[idx_te], np.asarray(out[a]["pred"]), np.asarray(out[b]["pred"]))
                out["mcnemar"][f"{a}_vs_{b}"] = {"a_only_correct": bb, "b_only_correct": cc, "p": p}
    (RES / "fixed_gse13159.json").write_text(json.dumps(out, default=_jsonable))

if what in ("all", "nested"):
    for model in models:
        nested_cv(X, y, model, "gse13159")
