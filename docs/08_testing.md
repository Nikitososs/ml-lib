# 08_testing — Тестирование

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `08_testing/splitting.py`

Train/test-сплит: явные функции `split_clf` / `split_reg`.

```python
"""Train/test-сплит: явные функции _clf / _reg."""
```

```python
from sklearn.model_selection import train_test_split
import paths
from common import RND
```

```python
def split_clf(X, y, test_size, seed=RND):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
```

```python
def split_reg(X, y, test_size, seed=RND):
    return train_test_split(X, y, test_size=test_size, random_state=seed)
```

## `08_testing/metrics.py`

Метрики классификации и регрессии.

```python
"""Метрики отдельным файлом: metrics_clf / metrics_reg."""
```

```python
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, precision_score,
                             recall_score, r2_score, roc_auc_score, root_mean_squared_error)
```

```python
def _base_clf_metrics(y_true, y_pred) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
            "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0)}
```

```python
def _roc_auc(y_true, y_proba):
    try:
        return roc_auc_score(y_true, y_proba, multi_class="ovr")
    except Exception as e:
        print(f"[ROC-AUC] skip: {e}")
        return None
```

```python
def metrics_clf(y_true, y_pred, y_proba=None) -> dict:
    """Метрики классификации + печать."""
    m = _base_clf_metrics(y_true, y_pred)
    if y_proba is not None:
        auc = _roc_auc(y_true, y_proba)
        if auc is not None:
            m["roc_auc"] = auc
    print(f"[TEST] {m}")
    return m
```

```python
def metrics_reg(y_true, y_pred) -> dict:
    """Метрики регрессии + печать."""
    m = {"rmse": root_mean_squared_error(y_true, y_pred),
         "mae": mean_absolute_error(y_true, y_pred),
         "r2": r2_score(y_true, y_pred)}
    print(f"[TEST] {m}")
    return m
```
