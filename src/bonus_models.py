"""Bonus modeller (B1: derin öğrenme, B2: transformer tabanlı TabPFN) — sklearn uyumlu sarmalayıcılar.

İkisi de ana deneylerle AYNI sızıntısız pipeline'ın son adımı olarak çalışır; böylece aynı dış katlar,
aynı iç döngü seçimi ve aynı metrikler kullanılır (bkz. ml_core.nested_cv).
"""
import os

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import SEED
from ml_core import make_pipeline

# TabPFN, CPU'da 1.000'den fazla eğitim örneğini varsayılan olarak reddeder (yavaş olduğu için).
# GSE13159 eğitim katları ~1.030 örnektir; CPU'da çalıştırmaya açıkça izin verilir (GPU varsa TABPFN_DEVICE=cuda).
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")


class TorchMLP(ClassifierMixin, BaseEstimator):
    """Dropout ve weight decay'li çok katmanlı algılayıcı (MLP).

    Erken durdurma: `fit`e verilen eğitim verisinin katmanlı %20'si doğrulama için ayrılır; doğrulama kaybı
    `patience` epoch boyunca iyileşmezse eğitim durur ve en iyi ağırlıklar geri yüklenir. `fit` yalnızca
    eğitim katını gördüğü için erken durdurma da dış test katını (ve iç doğrulama katını) hiç görmez.
    Sınıf dengesizliği: kayıpta pozitif sınıf ağırlığı (n_ALL / n_AML).
    """

    def __init__(self, hidden=64, dropout=0.5, weight_decay=1e-2, lr=1e-3, max_epochs=200, patience=20,
                 batch_size=32, val_fraction=0.2, random_state=SEED, init_state=None, freeze_first=False):
        self.hidden, self.dropout, self.weight_decay, self.lr = hidden, dropout, weight_decay, lr
        self.max_epochs, self.patience, self.batch_size = max_epochs, patience, batch_size
        self.val_fraction, self.random_state = val_fraction, random_state
        self.init_state, self.freeze_first = init_state, freeze_first

    def _net(self, d):
        import torch.nn as nn
        h = self.hidden
        return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(self.dropout),
                             nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(self.dropout), nn.Linear(h // 2, 1))

    def fit(self, X, y):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(self.random_state)
        self.classes_ = np.array([0, 1])
        X = np.asarray(X, np.float32)
        y = np.asarray(y, np.float32)
        tr, va = train_test_split(np.arange(len(y)), test_size=self.val_fraction, stratify=y,
                                  random_state=self.random_state)
        Xt, yt, Xv, yv = (torch.from_numpy(a) for a in (X[tr], y[tr], X[va], y[va]))
        net = self._net(X.shape[1])
        if self.init_state is not None:                       # aktarım öğrenmesi: ön eğitimli ağırlıklar
            net.load_state_dict(self.init_state)
            if self.freeze_first:
                for p in net[0].parameters():
                    p.requires_grad = False
        pos_w = torch.tensor(float((yt == 0).sum() / max(1.0, float((yt == 1).sum()))))
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=self.lr,
                                weight_decay=self.weight_decay)
        g = torch.Generator().manual_seed(self.random_state)
        best, best_state, wait = np.inf, None, 0
        self.train_loss_, self.val_loss_ = [], []
        for epoch in range(self.max_epochs):
            net.train()
            perm = torch.randperm(len(yt), generator=g)
            for i in range(0, len(yt), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss_fn(net(Xt[b]).squeeze(1), yt[b]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                tl = float(loss_fn(net(Xt).squeeze(1), yt))
                vl = float(loss_fn(net(Xv).squeeze(1), yv))
            self.train_loss_.append(tl)
            self.val_loss_.append(vl)
            if vl < best - 1e-4:
                best, wait = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin(self.val_loss_)) + 1
        self.net_ = net.eval()
        return self

    def predict_proba(self, X):
        import torch
        with torch.no_grad():
            p = torch.sigmoid(self.net_(torch.from_numpy(np.asarray(X, np.float32))).squeeze(1)).numpy()
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TabPFNv2(ClassifierMixin, BaseEstimator):
    """TabPFN v2 (Hollmann ve ark., Nature 2025): tablo verisi için önceden eğitilmiş transformer.
    Eğitim yok; `fit` eğitim katını bağlam olarak saklar, tahmin tek ileri geçişle (in-context) yapılır.
    Öznitelik sınırı ~500 olduğundan pipeline'da önce F-testi ile k<=500 gen seçilir."""

    def __init__(self, n_estimators=4, random_state=SEED):
        self.n_estimators, self.random_state = n_estimators, random_state

    def fit(self, X, y):
        import torch
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        torch.set_num_threads(1)
        self.classes_ = np.array([0, 1])
        self.model_ = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, device=os.environ.get("TABPFN_DEVICE", "cpu"), n_estimators=self.n_estimators, random_state=self.random_state)
        self.model_.fit(np.asarray(X, np.float32), np.asarray(y))
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, np.float32))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


BONUS_GRIDS = {
    "mlp": {"select__k": [50, 200, 1000], "clf__hidden": [32, 128], "clf__dropout": [0.2, 0.5],
            "clf__weight_decay": [1e-4, 1e-2]},
    "tabpfn": {"select__k": [50, 200, 500]},
}


def bonus_pipeline(model, dataset="golub", seed=SEED, variant="base"):
    """Ana deneylerdeki ön işleme + gen seçimi adımları aynen; yalnızca son sınıflandırıcı değişir."""
    base = make_pipeline("svm", dataset, seed, variant)
    big = dataset == "gse13159"
    clf = (TorchMLP(random_state=seed, batch_size=128 if big else 32, max_epochs=100 if big else 200,
                    patience=10 if big else 20)
           if model == "mlp" else TabPFNv2(random_state=seed))
    return Pipeline(base.steps[:-1] + [("clf", clf)])
