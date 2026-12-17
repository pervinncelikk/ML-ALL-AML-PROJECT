"""Veri setleri arası aktarım (AS3): bir veri setinde eğitilen model diğerinde hiç yeniden eğitilmeden sınanır.

Uyumlaştırma (ara rapordaki EDA ile aynı): prob -> gen sembolü (depoda sabitlenmiş eşleme), gen başına en yüksek
ortalamalı prob, iki platformdaki 5.493 ortak gen, veri seti içi z-skor (etiket kullanılmaz).
Hiperparametreler yalnızca KAYNAK veri setinde iç CV ile seçilir; HEDEF veri seti bir kez kullanılır.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from config import CLIP_HIGH, CLIP_LOW, PROC, SEED
from data_golub import load_golub, preprocess_log
from data_gse13159 import collapse_to_genes, find, read_gpl_annotation
from ml_core import (GRIDS, INNER_SCORING, MODELS, N_INNER, RES, FTestSelector, _jsonable, bootstrap_ci, compute_metrics,
                     make_clf, pick_best, scores_of)


def common_gene_matrices():
    Xg, yg, _, _, _, _ = load_golub()
    Gg = collapse_to_genes(preprocess_log(Xg, CLIP_LOW, CLIP_HIGH), read_gpl_annotation((find("GPL80*") or Path("GPL80"))))
    Xs = pd.read_parquet(PROC / "gse13159_allaml_expr.parquet")
    Xs = Xs.loc[:, Xs.notna().all()]
    ys = pd.read_csv(PROC / "gse13159_allaml_meta.csv", index_col=0).loc[Xs.index, "y"].values.astype(int)
    Gs = collapse_to_genes(Xs, read_gpl_annotation((find("GPL570*") or Path("GPL570"))))
    common = Gg.columns.intersection(Gs.columns)
    def z(A):                                                    # veri seti içi z-skor (sabit gen -> 0)
        sd = A.std(ddof=0).replace(0, np.nan)
        return ((A - A.mean()) / sd).fillna(0.0).values.astype(np.float32)
    return z(Gg[common]), yg.values.astype(int), z(Gs[common]), ys, np.asarray(common)


def transfer_pipeline(model):
    if model in MODELS:
        return Pipeline([("select", FTestSelector(100)), ("clf", make_clf(model, SEED))]), GRIDS[model]
    from bonus_models import BONUS_GRIDS, TabPFNv2, TorchMLP
    clf = TorchMLP(random_state=SEED) if model == "mlp" else TabPFNv2(random_state=SEED)
    return Pipeline([("select", FTestSelector(100)), ("clf", clf)]), BONUS_GRIDS[model]


if __name__ == "__main__":
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else MODELS
    Zg, yg, Zs, ys, common = common_gene_matrices()
    path = RES / "transfer.json"
    out = json.loads(path.read_text()) if path.exists() else {"n_common": len(common)}
    for model in models:
        for name, (Xa, ya, Xb, yb) in {"golub_to_gse13159": (Zg, yg, Zs, ys), "gse13159_to_golub": (Zs, ys, Zg, yg)}.items():
            pipe, grid = transfer_pipeline(model)
            gs = GridSearchCV(pipe, grid, scoring=INNER_SCORING, cv=StratifiedKFold(N_INNER, shuffle=True, random_state=SEED),
                              n_jobs=2, refit=pick_best).fit(Xa, ya)
            best = gs.best_estimator_
            pred, score = best.predict(Xb), scores_of(best, Xb)
            sel = common[best.named_steps["select"].support_]
            out[f"{model}_{name}"] = {"metrics": compute_metrics(yb, pred, score), "ci": bootstrap_ci(yb, pred, score, n_boot=1000),
                                      "best_params": gs.best_params_, "n_train": len(ya), "n_test": len(yb),
                                      "selected_genes": sel.tolist()}
            print(model, name, {k: round(v, 3) for k, v in out[f"{model}_{name}"]["metrics"].items() if isinstance(v, float)},
                  gs.best_params_, flush=True)
            path.write_text(json.dumps(out, default=_jsonable))
