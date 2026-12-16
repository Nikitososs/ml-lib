# 02_missing — Пропуски

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `02_missing/report.py`

Таблица пропусков и визуализация (missingno matrix/bar с fallback).

```python
"""Пропуски: отчёт + визуализация (только диагностика, без утечек)."""
```

```python
import matplotlib.pyplot as plt
import pandas as pd
import paths
from common import HAS_MSNO, save
```

```python
def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Таблица пропусков по столбцам: count + доля %."""
    rep = pd.DataFrame({"пропусков": df.isna().sum(), "доля, %": (df.isna().mean() * 100).round(2)})
    print(f"[MISSING]\n{rep[rep['пропусков'] > 0]}\nдубликатов={df.duplicated().sum()}")
    return rep
```

```python
def _msno_plot(df: pd.DataFrame, out: str) -> None:
    import missingno as msno
    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    msno.matrix(df, ax=ax[0]); msno.bar(df, ax=ax[1]); fig.suptitle("Missing values")
    save(fig, f"{out}/01_missing.png")
```

```python
def _bar_missing(df: pd.DataFrame, out: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    df.isna().mean().sort_values().plot.barh(ax=ax); ax.set_title("Missing rate")
    save(fig, f"{out}/01_missing.png")
```

```python
def plot_missing(df: pd.DataFrame, out="reports") -> None:
    """Матрица + bar пропусков (missingno, иначе fallback)."""
    if df.isna().sum().sum() == 0:
        return
    (_msno_plot if HAS_MSNO else _bar_missing)(df, out)
```
