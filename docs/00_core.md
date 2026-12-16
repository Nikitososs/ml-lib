# 00_core — Ядро и утилиты

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `00_core/common.py`

Общие константы (`RND`), сохранение графиков (`save`), флаги доступности опциональных библиотек (`HAS_*`).

```python
"""Общее: seed, сохранение графиков, флаги опциональных зависимостей."""
```

```python
import warnings
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
```

```python
warnings.filterwarnings("ignore")
```

```python
matplotlib.use("Agg")
```

```python
RND = 42
```

```python
try:
    import missingno as msno; HAS_MSNO = True
except ImportError:
    HAS_MSNO = False
try:
    from xgboost import XGBClassifier, XGBRegressor; HAS_XGB = True
except ImportError:
    HAS_XGB = False
try:
    from lightgbm import LGBMClassifier, LGBMRegressor; HAS_LGB = True
except ImportError:
    HAS_LGB = False
try:
    from catboost import CatBoostClassifier, CatBoostRegressor; HAS_CAT = True
except ImportError:
    HAS_CAT = False
try:
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING); HAS_OPT = True
except ImportError:
    HAS_OPT = False
try:
    import shap; HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline; HAS_IMB = True
except ImportError:
    HAS_IMB = False
try:
    from pyod.models.iforest import IForest; HAS_PYOD = True
except ImportError:
    HAS_PYOD = False
try:
    from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
    HAS_INT = True
except ImportError:
    HAS_INT = False
```

```python
def _to_figure(fig):
    f = getattr(fig, "figure", fig)
    if hasattr(f, "get_figure") and not hasattr(f, "savefig"):
        f = f.get_figure()
    return f
```

```python
def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        f = _to_figure(fig); f.tight_layout(); f.savefig(path, dpi=120)
    except Exception as e:
        print(f"[PLOT] не сохранён {path}: {e}")
    finally:
        plt.close("all")
```
