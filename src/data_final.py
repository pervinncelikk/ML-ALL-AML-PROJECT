"""Final deneyleri için veri yükleyiciler (numpy matrisleri + öznitelik adları)."""
import numpy as np
import pandas as pd

from config import PROC
from data_golub import load_golub


def golub_arrays():
    """X: 72 x 7129 ham ifade, y: ALL=0/AML=1, is_train: modüldeki 38/34 bölme, probes, genes(açıklama)."""
    X, y, s, _, genes, _ = load_golub()
    return X.values.astype(float), y.values.astype(int), (s.values == "train"), X.columns.values, genes


def gse_arrays():
    """X: 1292 x 54630 (DQN, 0-1 ölçek), y: ALL=0/AML=1, prob kimlikleri, meta."""
    if not (PROC / "gse13159_allaml_expr.parquet").exists():      # ilk çalıştırmada seri matrisinden üret
        from data_gse13159 import build_subset
        build_subset()
    X = pd.read_parquet(PROC / "gse13159_allaml_expr.parquet")
    meta = pd.read_csv(PROC / "gse13159_allaml_meta.csv", index_col=0).loc[X.index]
    X = X.loc[:, X.notna().all()]                       # tümü NaN olan 45 AFFX kontrol probu atılır
    return X.values.astype(np.float32), meta["y"].values.astype(int), X.columns.values, meta
