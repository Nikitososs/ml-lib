# 03_outliers — Выбросы

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `03_outliers/detection.py`

Флаги IQR/MAD/IsolationForest, матрица флагов, график, шаг train-only и удаление выбросов.

```python
"""Выбросы train-only: IQR/MAD флаги + IsolationForest/pyod + матрица флагов."""
```

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import paths
from common import HAS_PYOD, RND, save
from sklearn.ensemble import IsolationForest
```

```python
def _validate(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError("Пустой DataFrame для детекции.")
    if frame.isna().any().any():
        raise ValueError("Сначала импутация (train-only), потом детекция.")
    if not all(pd.api.types.is_numeric_dtype(t) for t in frame.dtypes):
        raise ValueError("Только числовые признаки.")
```

```python
def iqr_flags(frame: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    q1, q3 = frame.quantile(0.25), frame.quantile(0.75)
    iqr = q3 - q1
    return frame.lt(q1 - k * iqr) | frame.gt(q3 + k * iqr)
```

```python
def mad_flags(frame: pd.DataFrame, thr: float = 3.5) -> pd.DataFrame:
    med = frame.median()
    mad = frame.sub(med).abs().median().replace(0, np.nan)
    return (0.6745 * frame.sub(med).div(mad)).abs().gt(thr).fillna(False)
```

```python
def _pyod_flags(Xn: np.ndarray, frac: float) -> np.ndarray | None:
    if not HAS_PYOD:
        return None
    try:
        from pyod.models.iforest import IForest
        return np.where(IForest(contamination=frac, random_state=RND).fit_predict(Xn) == 0, -1, 1)
    except Exception:
        return None
```

```python
def isolation_flags(frame: pd.DataFrame, frac: float = 0.02) -> np.ndarray:
    """1=inlier, -1=outlier. pyod.IForest если есть, иначе sklearn."""
    Xn = frame.values
    if len(Xn) < 10:
        return np.ones(len(Xn))
    flags = _pyod_flags(Xn, frac)
    if flags is not None:
        return flags
    return IsolationForest(contamination=frac, random_state=RND).fit_predict(Xn)
```

```python
def flags_matrix(X_num: pd.DataFrame, frac: float = 0.02) -> pd.DataFrame:
    """Матрица флагов: iqr/mad/isolation по строкам + столбец outlier_any."""
    filled = X_num.fillna(X_num.median(numeric_only=True))
    _validate(filled)
    m = pd.DataFrame(index=X_num.index)
    m["iqr"] = iqr_flags(filled).any(axis=1)
    m["mad"] = mad_flags(filled).any(axis=1)
    m["isolation"] = isolation_flags(filled, frac) == -1
    m["outlier_any"] = m[["iqr", "mad", "isolation"]].any(axis=1)
    return m
```

```python
def plot_anomalies(Xtr_num: pd.DataFrame, flags: np.ndarray, out="reports") -> None:
    col = Xtr_num.columns[0] if len(Xtr_num.columns) else None
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(range(len(flags)), Xtr_num[col].values if col is not None else range(len(flags)),
               c=np.where(flags == -1, "red", "steelblue"), s=8, alpha=0.6)
    ax.set_title(f"Anomalies: {(flags == -1).sum()} / {len(flags)} ({col})")
    save(fig, f"{out}/07_anomalies.png")
    print(f"[ANOMALY] outliers={(flags == -1).sum()}")
```

```python
def flag_outliers(Xtr_num: pd.DataFrame, out="reports", frac: float = 0.02) -> np.ndarray:
    """Шаг выбросов: флаги + график + матрица флагов в CSV. Возвращает флаги."""
    flags = isolation_flags(Xtr_num.fillna(Xtr_num.median(numeric_only=True)), frac)
    plot_anomalies(Xtr_num, flags, out)
    m = flags_matrix(Xtr_num, frac)
    m.to_csv(f"{out}/07_flags_matrix.csv")
    print(f"[FLAGS]\n{m.sum()}")
    return flags
```

```python
def drop_outliers(X: pd.DataFrame, y: pd.Series, flags: np.ndarray):
    """Убрать строки, помеченные как выбросы (-1)."""
    keep = flags == 1
    return X.iloc[keep], y.iloc[keep]
```
