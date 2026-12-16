# 04_preprocessing — Базовая предобработка

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `04_preprocessing/base.py`

Препроцессоры `_clf` / `_reg`: импутация median/mode, StandardScaler, OneHotEncoder.

```python
"""Базовая предобработка: числовые median+scaler, категориальные mode+one-hot."""
```

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
```

```python
def _num_cat(X: pd.DataFrame):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    return num, cat
```

```python
def _num_pipe():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
```

```python
def _cat_pipe():
    return Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                     ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
```

```python
def _build(X: pd.DataFrame):
    num, cat = _num_cat(X)
    pre = ColumnTransformer([("num", _num_pipe(), num), ("cat", _cat_pipe(), cat)])
    return pre, num, cat
```

```python
def build_preprocessor_clf(X: pd.DataFrame):
    """Препроцессор для классификации."""
    return _build(X)
```

```python
def build_preprocessor_reg(X: pd.DataFrame):
    """Препроцессор для регрессии."""
    return _build(X)
```
