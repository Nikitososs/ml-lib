"""Признаки: препроцессоры _clf / _reg + datetime-hook."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _is_date_col(series: pd.Series, name) -> bool:
    try:
        return "date" in str(name).lower() or np.issubdtype(np.dtype(series.dtype), np.datetime64)
    except Exception:
        return False


def _add_date_col(X: pd.DataFrame, c) -> None:
    try:
        d = pd.to_datetime(X[c], errors="coerce")
        if d.notna().sum() > 0:
            X[c + "_year"] = d.dt.year
            X[c + "_month"] = d.dt.month
    except Exception:
        pass


def add_date_parts(X: pd.DataFrame) -> pd.DataFrame:
    """Hook: datetime-колонки -> year/month."""
    X = X.copy()
    for c in list(X.columns):
        if _is_date_col(X[c], c):
            _add_date_col(X, c)
    return X


def _build(X: pd.DataFrame):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)])
    return pre, num, cat


def build_preprocessor_clf(X: pd.DataFrame):
    """Препроцессор для классификации."""
    return _build(X)


def build_preprocessor_reg(X: pd.DataFrame):
    """Препроцессор для регрессии."""
    return _build(X)
