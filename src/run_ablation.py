"""Ablasyon deneyleri (Golub, aynı 5x5 iç içe CV, aynı dış katlar).

  python run_ablation.py k        # öznitelik sayısı (k) – performans eğrisi
  python run_ablation.py prep     # ön işleme seçimlerinin etkisi
  python run_ablation.py leak     # veri sızıntısı gösterimi (gen seçimi CV dışında yapılırsa)
  python run_ablation.py search   # Grid / Randomized / Bayesian (Optuna) arama karşılaştırması
  python run_ablation.py curves   # eğitim / doğrulama kayıp eğrileri (doğrulama ve öğrenme eğrileri)
"""
import json
import sys
import time

import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from config import SEED
from data_final import golub_arrays
from ml_core import (INNER_SCORING, MODELS, N_INNER, RES, FTestSelector, _jsonable, compute_metrics, make_grid,
                     make_pipeline, nested_cv, outer_splits, pick_best, scores_of)

X, y, is_tr, probes, genes = golub_arrays()
what = sys.argv[1]
models = sys.argv[2].split(",") if len(sys.argv) > 2 else MODELS

K_CURVE = [5, 10, 20, 50, 100, 200, 500, 1000, None]          # None = varyasyon filtresinden geçen tüm genler
VARIANTS = ["clip20", "no_varfilt", "no_log", "impute_mean", "impute_median", "impute_knn",
            "minmax", "no_scale", "pca", "no_class_weight", "smote"]

if what == "k":
    for model in models:
        for k in K_CURVE:
            nested_cv(X, y, model, "golub", tag=f"golub_{model}_k{k or 'all'}", k_fixed=k, verbose=False)
            print(model, k, "bitti", flush=True)

if what == "prep":
    for variant in (sys.argv[3].split(",") if len(sys.argv) > 3 else VARIANTS):
        for model in models:
            nested_cv(X, y, model, "golub", tag=f"golub_{model}_{variant}", variant=variant, verbose=False)
            print(model, variant, "bitti", flush=True)

if what == "leak":
    # Doğru: gen seçimi pipeline içinde (her eğitim katında yeniden).  Sızıntılı: en iyi k gen TÜM 72 örnek ve
    # etiketleriyle bir kez seçilir, sonra CV yapılır (Ambroise ve McLachlan 2002'nin gösterdiği seçim yanlılığı).
    # Etkiyi görünür kılmak için etiketler rastgele karıştırılarak da tekrarlanır: gerçek sinyal yokken
    # doğru protokol ~%50 dengeli doğruluk vermelidir.
    out = {}
    k = 50
    for label_mode in ("real", "permuted"):
        for model in ("svm",):
            rows = {"correct": [], "leaky": []}
            for p in range(1 if label_mode == "real" else 20):
                yy = y if label_mode == "real" else np.random.default_rng(SEED + p).permutation(y)
                pipe0 = make_pipeline(model, "golub", SEED)
                pre = pipe0[:-2]                                         # kırp -> filtre -> log -> z-skor
                Z = pre.fit_transform(X)                                 # SIZINTI: tüm veride
                leak_idx = FTestSelector(k).fit(Z, yy).support_           # SIZINTI: tüm etiketlerle gen seçimi
                for r, f, tr, te in outer_splits(yy, n_repeats=1):
                    ok = make_pipeline(model, "golub", SEED).set_params(select__k=k).fit(X[tr], yy[tr])
                    rows["correct"].append(compute_metrics(yy[te], ok.predict(X[te]), scores_of(ok, X[te])))
                    clf = make_pipeline(model, "golub", SEED).named_steps["clf"].fit(Z[tr][:, leak_idx], yy[tr])
                    rows["leaky"].append(compute_metrics(yy[te], clf.predict(Z[te][:, leak_idx]),
                                                         scores_of(clf, Z[te][:, leak_idx])))
            out[label_mode] = {kk: {m: float(np.mean([d[m] for d in v])) for m in ("accuracy", "balanced_accuracy", "roc_auc")}
                               for kk, v in rows.items()}
            print(label_mode, out[label_mode], flush=True)
    (RES / "leakage_demo.json").write_text(json.dumps(out, default=_jsonable))

if what == "search":
    # Aynı dış katlarda (1 tekrar) üç arama stratejisi: ızgara (tam), rastgele (20 deneme), Bayesian/TPE (20 deneme).
    import optuna
    from scipy.stats import loguniform
    from sklearn.model_selection import cross_validate
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    DIST = {"enlr": {"select__k": [10, 50, 200, 1000], "clf__C": loguniform(1e-2, 1e1), "clf__l1_ratio": [0.1, 0.5, 0.9]},
            "svm": {"select__k": [10, 50, 200, 1000], "clf__C": loguniform(1e-3, 1e1)},
            "rf": {"select__k": [10, 50, 200, 1000], "clf__max_features": ["sqrt", "log2"], "clf__min_samples_leaf": [1, 3, 5]}}
    out = {}
    for model in models:
        out[model] = {s: [] for s in ("grid", "random", "optuna")}
        for r, f, tr, te in outer_splits(y, n_repeats=1):
            inner = StratifiedKFold(N_INNER, shuffle=True, random_state=SEED)
            for strat in ("grid", "random", "optuna"):
                pipe = make_pipeline(model, "golub", SEED)
                t0 = time.perf_counter()
                if strat == "grid":
                    s = GridSearchCV(pipe, make_grid(model), scoring=INNER_SCORING, cv=inner, n_jobs=2, refit=pick_best).fit(X[tr], y[tr])
                    best, n_eval = s.best_estimator_, len(s.cv_results_["params"])
                elif strat == "random":
                    s = RandomizedSearchCV(pipe, DIST[model], n_iter=20, scoring=INNER_SCORING, cv=inner, n_jobs=2,
                                           refit=pick_best, random_state=SEED).fit(X[tr], y[tr])
                    best, n_eval = s.best_estimator_, 20
                else:
                    def objective(trial):
                        params = {"select__k": trial.suggest_categorical("select__k", [10, 50, 200, 1000])}
                        if model == "enlr":
                            params["clf__C"] = trial.suggest_float("clf__C", 1e-2, 1e1, log=True)
                            params["clf__l1_ratio"] = trial.suggest_categorical("clf__l1_ratio", [0.1, 0.5, 0.9])
                        elif model == "svm":
                            params["clf__C"] = trial.suggest_float("clf__C", 1e-3, 1e1, log=True)
                        else:
                            params["clf__max_features"] = trial.suggest_categorical("clf__max_features", ["sqrt", "log2"])
                            params["clf__min_samples_leaf"] = trial.suggest_categorical("clf__min_samples_leaf", [1, 3, 5])
                        cv = cross_validate(make_pipeline(model, "golub", SEED).set_params(**params), X[tr], y[tr],
                                            scoring=INNER_SCORING, cv=inner, n_jobs=2)
                        return cv["test_bacc"].mean() + 1e-3 * cv["test_auc"].mean()   # eşitlikte AUC
                    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
                    study.optimize(objective, n_trials=20)
                    best = make_pipeline(model, "golub", SEED).set_params(**study.best_params).fit(X[tr], y[tr])
                    n_eval = 20
                t = time.perf_counter() - t0
                m = compute_metrics(y[te], best.predict(X[te]), scores_of(best, X[te]))
                out[model][strat].append({"bacc": m["balanced_accuracy"], "auc": m["roc_auc"], "time_s": t, "n_eval": n_eval})
            print(model, f, {s: round(out[model][s][-1]["bacc"], 3) for s in out[model]}, flush=True)
        (RES / "search_comparison.json").write_text(json.dumps(out, default=_jsonable))

if what == "curves":
    # Eğitim ve doğrulama kaybı: (i) düzenlileştirme gücüne göre (doğrulama eğrisi), (ii) eğitim örneği sayısına göre
    # (öğrenme eğrisi). Tüm ön işleme her katta yeniden öğrenilir. Kayıp: log-kayıp (ENLR, RF) / menteşe kaybı (SVM).
    from sklearn.metrics import hinge_loss, log_loss
    from sklearn.model_selection import RepeatedStratifiedKFold

    def loss_of(pipe, A, b):
        clf = pipe.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            return log_loss(b, np.clip(pipe.predict_proba(A)[:, 1], 1e-6, 1 - 1e-6), labels=[0, 1])
        return hinge_loss(b, pipe.decision_function(A), labels=[0, 1])

    SWEEP = {"enlr": ("clf__C", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100], {"select__k": 200, "clf__l1_ratio": 0.5}),
             "svm": ("clf__C", [1e-5, 1e-4, 3e-4, 0.001, 0.003, 0.01, 0.03, 0.1, 1, 10], {"select__k": 200}),
             "rf": ("clf__min_samples_leaf", [1, 2, 3, 5, 8, 12, 16, 20], {"select__k": 200, "clf__max_features": "sqrt"})}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    splits = list(cv.split(X, y))
    out = {"validation": {}, "learning": {}}
    for model in models:
        name, values, fixed = SWEEP[model]
        tr_l, va_l = np.zeros((len(values), len(splits))), np.zeros((len(values), len(splits)))
        for i, v in enumerate(values):
            for j, (tr, te) in enumerate(splits):
                p = make_pipeline(model, "golub", SEED).set_params(**fixed, **{name: v}).fit(X[tr], y[tr])
                tr_l[i, j], va_l[i, j] = loss_of(p, X[tr], y[tr]), loss_of(p, X[te], y[te])
        out["validation"][model] = {"param": name, "values": values, "fixed": fixed, "train_mean": tr_l.mean(1), "train_std": tr_l.std(1),
                                    "val_mean": va_l.mean(1), "val_std": va_l.std(1)}
        sizes = [12, 20, 30, 40, 50, 57]
        tr_l, va_l = np.zeros((len(sizes), len(splits))), np.zeros((len(sizes), len(splits)))
        for i, n in enumerate(sizes):
            for j, (tr, te) in enumerate(splits):
                rng = np.random.default_rng(SEED + j)
                sub = np.r_[rng.permutation(tr[y[tr] == 0])[: int(round(n * 47 / 72))], rng.permutation(tr[y[tr] == 1])[: n - int(round(n * 47 / 72))]]
                p = make_pipeline(model, "golub", SEED).set_params(**fixed).fit(X[sub], y[sub])
                tr_l[i, j], va_l[i, j] = loss_of(p, X[sub], y[sub]), loss_of(p, X[te], y[te])
        out["learning"][model] = {"sizes": sizes, "train_mean": tr_l.mean(1), "val_mean": va_l.mean(1), "val_std": va_l.std(1)}
        print(model, "eğriler bitti", flush=True)
    (RES / "loss_curves.json").write_text(json.dumps(out, default=_jsonable))
