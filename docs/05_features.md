# 05_features — Фича-инжиниринг

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `05_features/engineering.py`

Datetime-признаки, MI-скоры, PCA-вложение.

```python
"""Фича-инжиниринг: datetime-признаки, MI-скоры, PCA-вложение."""
```

```python
import numpy as np
import pandas as pd
```

```python
def _is_date_col(series: pd.Series, name) -> bool:
    try:
        return "date" in str(name).lower() or np.issubdtype(np.dtype(series.dtype), np.datetime64)
    except Exception:
        return False
```

```python
def _add_date_col(X: pd.DataFrame, c) -> None:
    try:
        d = pd.to_datetime(X[c], errors="coerce")
        if d.notna().sum() > 0:
            X[c + "_year"] = d.dt.year
            X[c + "_month"] = d.dt.month
    except Exception:
        pass
```

```python
def add_date_parts(X: pd.DataFrame) -> pd.DataFrame:
    """Hook: datetime-колонки -> year/month."""
    X = X.copy()
    for c in list(X.columns):
        if _is_date_col(X[c], c):
            _add_date_col(X, c)
    return X
```

```python
def _impute_for_mi(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy()
    for c in df.select_dtypes(include=np.number).columns:
        df[c] = df[c].fillna(df[c].median())
    for c in df.select_dtypes(exclude=np.number).columns:
        df[c] = pd.factorize(df[c].fillna("NA"))[0]
    return df
```

```python
def mi_scores(X: pd.DataFrame, y: pd.Series, task: str) -> pd.Series:
    """Mutual information каждого признака с таргетом."""
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
    mask = pd.Series(y).notna().values
    fn = mutual_info_classif if task == "clf" else mutual_info_regression
    mi = fn(_impute_for_mi(X).values[mask], pd.Series(y).values[mask], random_state=42)
    return pd.Series(mi, index=X.columns)
```

```python
def pca_embedding(X: pd.DataFrame) -> np.ndarray | None:
    """2D PCA-вложение (None, если числовых мало)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Xn = X.select_dtypes(include=np.number).dropna(axis=1, how="all")
    Xn = Xn.fillna(Xn.median(numeric_only=True))
    if Xn.shape[1] < 2 or len(Xn) < 10:
        return None
    return PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(Xn.values))
```
