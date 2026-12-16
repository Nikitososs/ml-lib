"""Базовая предобработка: числовые median+scaler, категориальные mode+one-hot."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _num_cat(X: pd.DataFrame):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    return num, cat


def _num_pipe():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])


def _cat_pipe():
    return Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                     ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])


def _build(X: pd.DataFrame):
    num, cat = _num_cat(X)
    pre = ColumnTransformer([("num", _num_pipe(), num), ("cat", _cat_pipe(), cat)])
    return pre, num, cat


def build_preprocessor_clf(X: pd.DataFrame):
    """Препроцессор для классификации."""
    return _build(X)


def build_preprocessor_reg(X: pd.DataFrame):
    """Препроцессор для регрессии."""
    return _build(X)
