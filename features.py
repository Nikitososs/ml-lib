"""Признаки: дублированные препроцессоры _clf / _reg (без автоопределения)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_date_parts(X: pd.DataFrame) -> pd.DataFrame:
    """Hook: datetime-колонки -> year/month. Возвращает новый DataFrame."""
    X = X.copy()
    for c in list(X.columns):
        try:
            if "date" in str(c).lower() or np.issubdtype(np.dtype(X[c].dtype), np.datetime64):
                d = pd.to_datetime(X[c], errors="coerce")
                if d.notna().sum() > 0:
                    X[c + "_year"] = d.dt.year
                    X[c + "_month"] = d.dt.month
        except Exception:
            pass
    return X


def _build(X: pd.DataFrame):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    return pre, num, cat


def build_preprocessor_clf(X: pd.DataFrame):
    """Препроцессор для классификации."""
    return _build(X)


def build_preprocessor_reg(X: pd.DataFrame):
    """Препроцессор для регрессии (та же схема, отдельная функция под _reg)."""
    return _build(X)
