"""Final deneyleri için veri yükleyiciler (numpy matrisleri + öznitelik adları)."""
import numpy as np
import pandas as pd

from config import PROC
from data_golub import load_golub


def golub_arrays():
    """X: 72 x 7129 ham ifade, y: ALL=0/AML=1, is_train: modüldeki 38/34 bölme, probes, genes(açıklama)."""
    X, y, s, _, genes, _ = load_golub()
    return X.values.astype(float), y.values.astype(int), (s.values == "train"), X.columns.values, genes

