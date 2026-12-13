"""Bonus deneyleri — B1 (MLP) ve B2 (TabPFN v2): ana deneylerle aynı dış katlar, aynı iç döngü, aynı metrikler.

Kullanım:  python run_bonus.py golub mlp|tabpfn [fixed|nested]
           python run_bonus.py gse13159 mlp|tabpfn [fixed|nested]
"""
import json
import sys

import numpy as np
from sklearn.model_selection import train_test_split

from bonus_models import BONUS_GRIDS, bonus_pipeline
from config import SEED
from ml_core import RES, _jsonable, fit_fixed_split, nested_cv

dataset, model = sys.argv[1], sys.argv[2]
what = sys.argv[3] if len(sys.argv) > 3 else "all"

if dataset == "golub":
    from data_final import golub_arrays
    X, y, is_tr, _, _ = golub_arrays()
    idx_tr, idx_te = np.where(is_tr)[0], np.where(~is_tr)[0]
else:
    from data_final import gse_arrays
    X, y, _, _ = gse_arrays()
    idx_tr, idx_te = train_test_split(np.arange(len(y)), train_size=38 / 72, stratify=y, random_state=SEED)


def extra(best):
    """MLP için eğitim/doğrulama kayıp eğrileri (epoch başına) saklanır."""
    clf = best.named_steps["clf"]
    if hasattr(clf, "train_loss_"):
        return {"train_loss": clf.train_loss_, "val_loss": clf.val_loss_, "best_epoch": clf.best_epoch_}
    return {}


n_jobs = 2
if what in ("all", "fixed"):
    best, r = fit_fixed_split(X[idx_tr], y[idx_tr], X[idx_te], y[idx_te], model, dataset=dataset,
                              grid=BONUS_GRIDS[model], pipeline_fn=bonus_pipeline, n_jobs=n_jobs)
    r.update(extra(best))
    (RES / f"fixed_{dataset}_{model}.json").write_text(json.dumps(r, default=_jsonable))
    print(model, {k: round(v, 3) for k, v in r["metrics"].items() if isinstance(v, float)}, r["best_params"], flush=True)
if what in ("all", "nested"):
    nested_cv(X, y, model, dataset, grid=BONUS_GRIDS[model], pipeline_fn=bonus_pipeline, extra_fn=extra, n_jobs=n_jobs)
