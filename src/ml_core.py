"""Final deneylerinin ortak çekirdeği: sızıntısız pipeline, arama uzayları, metrikler, iç içe CV.

Sızıntı kuralı: veriden öğrenilen HER adım (varyasyon filtresi, imputasyon, ölçekleme, gen seçimi,
yeniden örnekleme, sınıflandırıcı) sklearn Pipeline içindedir. Pipeline yalnızca eğitim katında
`fit` edilir; doğrulama/test katı yalnızca `transform`/`predict` görür.
"""
import json
import time
import warnings

import numpy as np
from joblib import Memory
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import CLIP_HIGH, CLIP_LOW, DIFF_MIN, FOLD_MIN, ROOT, SEED, TAB

warnings.filterwarnings("ignore", category=ConvergenceWarning)

N_REPEATS, N_OUTER, N_INNER = 5, 5, 5          # 5x tekrarlı 5-kat dış döngü, 5-kat iç döngü
INNER_SCORING = {"bacc": "balanced_accuracy", "auc": "roc_auc"}   # iç döngü ölçütleri


def pick_best(cv_results):
    """İç döngüde model seçimi: (1) en yüksek ortalama dengeli doğruluk, (2) eşitlikte en yüksek ROC-AUC,
    (3) yine eşitlikte ızgaradaki ilk (en yalın: küçük k, güçlü düzenlileştirme) yapılandırma.
    Yalnızca AUC kullanmak eşik hatalarını göremediği, yalnızca doğruluk kullanmak çok eşitlik ürettiği için."""
    b = np.round(cv_results["mean_test_bacc"], 6)
    a = np.round(cv_results["mean_test_auc"], 6)
    return int(np.lexsort((np.arange(len(b)), -a, -b))[0])
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]
MODELS = ["enlr", "svm", "rf"]                 # zorunlu 3 ML yöntemi
RES = TAB / "final"
RES.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- dönüştürücüler
def _clip(X, low=CLIP_LOW, high=CLIP_HIGH):
    return np.clip(X, low, high)


def _log2_raw(X):
    """Kırpmasız log2 (modül yaklaşımı): <=0 değerler -inf/NaN üretir, bunlar NaN yapılır."""
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.log2(X)
    Z[~np.isfinite(Z)] = np.nan
    return Z


class VariationFilter(BaseEstimator, TransformerMixin):
    """Dudoit ve ark. (2002) filtresi: max/min > fold ve max-min > diff (kırpılmış ham ölçekte).
    Eşiği geçen genler YALNIZCA eğitim katından belirlenir."""

    def __init__(self, fold=FOLD_MIN, diff=DIFF_MIN):
        self.fold, self.diff = fold, diff

    def fit(self, X, y=None):
        mx, mn = X.max(0), X.min(0)
        self.support_ = (mx / mn > self.fold) & (mx - mn > self.diff)
        return self

    def transform(self, X):
        return X[:, self.support_]


_MEM = Memory(str(ROOT / ".cache_sklearn"), verbose=0)


@_MEM.cache
def _knn_impute(X_train, X, n_neighbors):
    return KNNImputer(n_neighbors=n_neighbors, keep_empty_features=True).fit(X_train).transform(X)


class CachedKNNImputer(BaseEstimator, TransformerMixin):
    """KNN ile eksik değer doldurma. Komşular YALNIZCA eğitim katından aranır. Izgara aramasında aynı
    (eğitim katı, dönüştürülen veri) çifti defalarca geldiği için sonuç diskte önbelleğe alınır (yalnız hız için)."""

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        self.X_train_ = np.asarray(X)
        return self

    def transform(self, X):
        return _knn_impute(self.X_train_, np.asarray(X), self.n_neighbors)


class TopVariance(BaseEstimator, TransformerMixin):
    """Eğitim katında varyansı en yüksek n özniteliği tutar (denetimsiz filtre)."""

    def __init__(self, n=5000):
        self.n = n

    def fit(self, X, y=None):
        v = X.var(0)
        self.support_ = np.zeros(X.shape[1], bool)
        self.support_[np.argsort(-v, kind="stable")[: self.n]] = True
        return self

    def transform(self, X):
        return X[:, self.support_]


class FTestSelector(BaseEstimator, TransformerMixin):
    """Filtre tipi gen seçimi: ANOVA F-testi (iki sınıfta t-testine denk) ile en iyi k gen.
    k=None ise tüm genler tutulur. Skorlar YALNIZCA eğitim katından hesaplanır."""

    def __init__(self, k=100):
        self.k = k

    def fit(self, X, y):
        with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
            warnings.simplefilter("ignore")                   # sabit sütunlarda F tanımsızdır -> 0 kabul edilir
            F, _ = f_classif(X, y)
        F = np.nan_to_num(F, nan=0.0)
        k = X.shape[1] if self.k is None else min(self.k, X.shape[1])
        self.support_ = np.zeros(X.shape[1], bool)
        self.support_[np.argsort(-F, kind="stable")[:k]] = True
        self.scores_ = F
        return self

    def transform(self, X):
        return X[:, self.support_]


# ----------------------------------------------------------------------------- modeller ve arama uzayları
def make_clf(model, seed=SEED, class_weight="balanced"):
    if model == "enlr":   # elastik ağ düzenlileştirmeli lojistik regresyon (gömülü gen seçimi)
        return LogisticRegression(solver="saga", l1_ratio=0.5, C=1.0, class_weight=class_weight,
                                  max_iter=5000, tol=1e-3, random_state=seed)
    if model == "svm":    # doğrusal çekirdekli destek vektör makinesi
        return SVC(kernel="linear", C=1.0, class_weight=class_weight, random_state=seed)
    if model == "rf":     # rastgele orman
        cw = "balanced_subsample" if class_weight == "balanced" else class_weight
        return RandomForestClassifier(n_estimators=300, class_weight=cw, random_state=seed, n_jobs=1)
    if model == "dt":     # modül taban çizgisi: karar ağacı
        return DecisionTreeClassifier(class_weight=class_weight, random_state=seed)
    raise ValueError(model)


K_GRID = [10, 50, 200, 1000]
GRIDS = {   # parametre · aralık · ölçek -> rapor Tablo (arama uzayı)
    "enlr": {"select__k": K_GRID, "clf__C": [0.01, 0.1, 1.0, 10.0], "clf__l1_ratio": [0.1, 0.5, 0.9]},
    "svm": {"select__k": K_GRID, "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
    "rf": {"select__k": K_GRID, "clf__max_features": ["sqrt", "log2"], "clf__min_samples_leaf": [1, 3, 5]},
    "dt": {"select__k": K_GRID, "clf__max_depth": [1, 2, 3, None], "clf__min_samples_leaf": [1, 3, 5]},
}


def make_pipeline(model, dataset="golub", seed=SEED, variant="base"):
    """Sızıntısız pipeline. `variant` ön işleme ablasyonları içindir (bkz. run_ablation.py).

    golub    : kırpma[100,16000] -> varyasyon filtresi -> log2 -> z-skor -> F-testi(k) -> sınıflandırıcı
    gse13159 : (veri 0-1 ölçeğinde, log yok) varyans filtresi -> z-skor -> F-testi(k) -> sınıflandırıcı
    """
    cw = None if variant == "no_class_weight" else "balanced"
    clf = make_clf(model, seed, cw)
    scale = ("scale", StandardScaler())
    if variant == "minmax":
        scale = ("scale", MinMaxScaler())
    elif variant == "no_scale":
        scale = ("scale", "passthrough")
    select = ("select", FTestSelector(k=100))
    if dataset == "gse13159":
        steps = [("varfilt", TopVariance(5000)), scale, select]
    elif variant in ("base", "minmax", "no_scale", "no_class_weight", "smote", "pca"):
        steps = [("clip", FunctionTransformer(_clip)), ("varfilt", VariationFilter()),
                 ("log", FunctionTransformer(np.log2)), scale, select]
    elif variant == "clip20":            # yönergedeki alt eşik 20
        steps = [("clip", FunctionTransformer(_clip, kw_args={"low": 20})), ("varfilt", VariationFilter()),
                 ("log", FunctionTransformer(np.log2)), scale, select]
    elif variant == "no_varfilt":
        steps = [("clip", FunctionTransformer(_clip)), ("log", FunctionTransformer(np.log2)), scale, select]
    elif variant == "no_log":
        steps = [("clip", FunctionTransformer(_clip)), ("varfilt", VariationFilter()), scale, select]
    elif variant in ("impute_mean", "impute_median", "impute_knn"):   # modül: log + INF/NaN doldurma
        imp = {"impute_mean": SimpleImputer(strategy="mean", keep_empty_features=True), "impute_median": SimpleImputer(strategy="median", keep_empty_features=True),
               "impute_knn": CachedKNNImputer(n_neighbors=5)}[variant]
        steps = [("log", FunctionTransformer(_log2_raw)), ("impute", imp), scale, select]
    else:
        raise ValueError(variant)
    if variant == "pca":                 # filtre yerine boyut indirgeme
        steps[-1] = ("select", PCA(n_components=10, random_state=seed))
    if variant == "smote":               # yeniden örnekleme yalnızca eğitim katında (imblearn Pipeline)
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(steps + [("smote", SMOTE(random_state=seed, k_neighbors=3)), ("clf", make_clf(model, seed, None))])
    return Pipeline(steps + [("clf", clf)])


def make_grid(model, variant="base", k_fixed="tune"):
    g = dict(GRIDS[model])
    if variant == "pca":
        g.pop("select__k")
        g["select__n_components"] = [2, 5, 10, 20]
    elif k_fixed != "tune":
        g["select__k"] = [k_fixed]
    return g


# ----------------------------------------------------------------------------- metrikler
def scores_of(est, X):
    """Sürekli karar skoru (ROC/PR için): olasılık varsa P(AML), yoksa karar fonksiyonu."""
    if hasattr(est, "predict_proba"):
        try:
            return est.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return est.decision_function(X)


def compute_metrics(y, pred, score):
    """Pozitif sınıf AML (=1). Duyarlılık = AML'yi yakalama, özgüllük = ALL'yi yakalama."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def outer_splits(y, n_repeats=N_REPEATS, n_outer=N_OUTER, seed=SEED):
    """Tüm yöntemlerde AYNI dış katlar (eşli karşılaştırma). Tekrar r için seed = SEED + r."""
    out = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_outer, shuffle=True, random_state=seed + r)
        for f, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            out.append((r, f, tr, te))
    return out


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def selected_features(pipe, n_features):
    """Pipeline'ın son sınıflandırıcıya ilettiği özniteliklerin özgün sütun indeksleri."""
    idx = np.arange(n_features)
    for name, step in pipe.steps[:-1]:
        if hasattr(step, "support_"):
            idx = idx[step.support_]
        elif isinstance(step, PCA):
            return None
    return idx


def nested_cv(X, y, model, dataset, tag=None, variant="base", k_fixed="tune", n_jobs=2,
              n_repeats=N_REPEATS, verbose=True, pipeline_fn=None, grid=None, extra_fn=None):
    """İç içe (nested) katmanlı CV. Dış döngü: performans tahmini; iç döngü: hiperparametre seçimi.
    Sonuçlar kat kat diske yazılır (yarıda kesilirse kaldığı yerden sürer)."""
    tag = tag or f"{dataset}_{model}"
    path = RES / f"nested_{tag}.json"
    done = json.loads(path.read_text())["folds"] if path.exists() else []
    have = {(d["repeat"], d["fold"]) for d in done}
    for r, f, tr, te in outer_splits(y, n_repeats):
        if (r, f) in have:
            continue
        seed = SEED + r
        pipe = (pipeline_fn or make_pipeline)(model, dataset, seed, variant)
        inner = StratifiedKFold(N_INNER, shuffle=True, random_state=seed)
        gs = GridSearchCV(pipe, grid or make_grid(model, variant, k_fixed), scoring=INNER_SCORING, cv=inner,
                          n_jobs=n_jobs, refit=pick_best)
        t0 = time.perf_counter()
        gs.fit(X[tr], y[tr])                              # YALNIZCA dış eğitim katı
        t_search = time.perf_counter() - t0
        best, cvr = gs.best_estimator_, gs.cv_results_
        t0 = time.perf_counter()
        pred, score = best.predict(X[te]), scores_of(best, X[te])
        t_pred = time.perf_counter() - t0
        m = compute_metrics(y[te], pred, score)
        sel = selected_features(best, X.shape[1])
        clf = best.named_steps["clf"]
        weights = None
        if sel is not None and hasattr(clf, "coef_"):
            weights = np.ravel(clf.coef_)
        elif sel is not None and hasattr(clf, "feature_importances_"):
            weights = clf.feature_importances_
        done.append({
            "repeat": r, "fold": f, "test_idx": te, "y_true": y[te], "pred": pred, "score": score,
            "metrics": m, "best_params": gs.best_params_, "inner_best_bacc": cvr["mean_test_bacc"][gs.best_index_],
            "inner_best_auc": cvr["mean_test_auc"][gs.best_index_],
            "train_score_auc": roc_auc_score(y[tr], scores_of(best, X[tr])),
            "t_search_s": t_search, "t_refit_s": gs.refit_time_, "t_predict_s": t_pred,
            "selected": sel, "weights": weights,
            "grid_params": [json.dumps(p, sort_keys=True, default=_jsonable) for p in cvr["params"]],
            "grid_mean_bacc": cvr["mean_test_bacc"], "grid_mean_auc": cvr["mean_test_auc"],
            **(extra_fn(best) if extra_fn else {}),
        })
        path.write_text(json.dumps({"dataset": dataset, "model": model, "variant": variant, "k_fixed": k_fixed,
                                    "n": len(y), "folds": done}, default=_jsonable))
        if verbose:
            print(f"[{tag}] r{r} f{f} bacc={m['balanced_accuracy']:.3f} auc={m['roc_auc']:.3f} "
                  f"{gs.best_params_} {t_search:.1f}s", flush=True)
    return json.loads(path.read_text())


def load_nested(tag):
    return json.loads((RES / f"nested_{tag}.json").read_text())


# ----------------------------------------------------------------------------- özet ve istatistik
def fold_matrix(res, metric):
    return np.array([d["metrics"][metric] for d in sorted(res["folds"], key=lambda d: (d["repeat"], d["fold"]))])


def corrected_ci(x, n_train, n_test, level=0.95):
    """Tekrarlı CV için Nadeau-Bengio (2003) düzeltmeli güven aralığı: katlar bağımsız olmadığından
    varyans (1/J + n_test/n_train) ile ölçeklenir."""
    x = np.asarray(x, float)
    J, m, v = len(x), x.mean(), x.var(ddof=1)
    half = stats.t.ppf(0.5 + level / 2, J - 1) * np.sqrt((1 / J + n_test / n_train) * v)
    return m, x.std(ddof=1), max(0.0, m - half), min(1.0, m + half)


def corrected_ttest(a, b, n_train, n_test):
    """Düzeltilmiş yeniden örnekleme t-testi (Nadeau ve Bengio 2003), eşli, iki yönlü."""
    d = np.asarray(a, float) - np.asarray(b, float)
    J, v = len(d), d.var(ddof=1)
    if v == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * v)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def mcnemar_exact(y, pa, pb):
    """Eşli tahminlerde kesin McNemar testi (iki yönlü binom)."""
    ca, cb = pa == y, pb == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def bootstrap_ci(y, pred, score, n_boot=2000, seed=SEED):
    """Sabit test setinde katmanlı bootstrap %95 Gİ (her sınıf kendi içinde yeniden örneklenir)."""
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    acc = {k: [] for k in METRICS}
    for _ in range(n_boot):
        idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        m = compute_metrics(y[idx], pred[idx], score[idx])
        for k in METRICS:
            acc[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}


def fit_fixed_split(Xtr, ytr, Xte, yte, model, dataset="golub", variant="base", n_jobs=2, grid=None, pipeline_fn=None):
    """(a) Sabit bölme: hiperparametreler yalnızca eğitim setinde iç CV ile seçilir;
    bağımsız test seti model seçimi bittikten sonra BİR KEZ kullanılır."""
    pipe = (pipeline_fn or make_pipeline)(model, dataset, SEED, variant)
    inner = StratifiedKFold(N_INNER, shuffle=True, random_state=SEED)
    gs = GridSearchCV(pipe, grid or make_grid(model, variant), scoring=INNER_SCORING, cv=inner, n_jobs=n_jobs, refit=pick_best)
    t0 = time.perf_counter()
    gs.fit(Xtr, ytr)
    t_search = time.perf_counter() - t0
    best = gs.best_estimator_
    pred, score = best.predict(Xte), scores_of(best, Xte)
    out = {"metrics": compute_metrics(yte, pred, score), "ci": bootstrap_ci(yte, pred, score),
           "best_params": gs.best_params_, "inner_best_bacc": float(gs.cv_results_["mean_test_bacc"][gs.best_index_]),
           "inner_best_auc": float(gs.cv_results_["mean_test_auc"][gs.best_index_]),
           "pred": pred, "score": score, "y_true": yte, "t_search_s": t_search, "t_refit_s": gs.refit_time_,
           "grid_params": [json.dumps(p, sort_keys=True, default=_jsonable) for p in gs.cv_results_["params"]],
           "grid_mean_bacc": gs.cv_results_["mean_test_bacc"], "grid_mean_auc": gs.cv_results_["mean_test_auc"]}
    return best, out
