# 11 — CLI и запуск

Код точек входа и порядок запуска.

## `paths.py`

Добавляет папки этапов `NN_*` в `sys.path` для коротких импортов.

```python
"""Добавляет папки этапов (NN_*) в sys.path для коротких импортов."""
```

```python
import sys
from pathlib import Path
```

```python
ROOT = Path(__file__).resolve().parent
```

```python
def add_stage_paths() -> None:
    for d in sorted(ROOT.iterdir()):
        if d.is_dir() and d.name[:2].isdigit() and str(d) not in sys.path:
            sys.path.append(str(d))
```

```python
add_stage_paths()
```

## `main.py`

CLI: `--data --target --labels --sep --task --trials --cv --smote --drop-anomalies --out`.

```python
"""Точка входа: полный CRISP-DM цикл (plain .py, без .ipynb).

Пример:
    python main.py --data data.csv --target churn --task clf --trials 50 --smote
"""
```

```python
from __future__ import annotations
import argparse
import paths
from loader import attach_labels, load_data
from pipeline import run
```

```python
def _base_parser():
    p = argparse.ArgumentParser(description="Universal ML pipeline (CRISP-DM, clf/reg)")
    p.add_argument("--data", required=True, help="CSV/Excel/Parquet с данными")
    p.add_argument("--target", required=True, help="Имя целевой колонки")
    p.add_argument("--task", default="clf", choices=["clf", "reg", "classification", "regression"])
    p.add_argument("--labels", default=None, help="Отдельный CSV с таргетом (по порядку строк)")
    return p
```

```python
def _run_parser(p):
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv", type=int, default=5, dest="cv_splits")
    p.add_argument("--smote", action="store_true", help="SMOTE (только clf)")
    p.add_argument("--drop-anomalies", action="store_true")
    p.add_argument("--out", default="reports")
    p.add_argument("--sep", default=None)
    return p
```

```python
def parse() -> argparse.Namespace:
    return _run_parser(_base_parser()).parse_args()
```

```python
def _run_kwargs(a) -> dict:
    kw = dict(test_size=a.test_size, cv_splits=a.cv_splits,
              drop_anomalies=a.drop_anomalies, out=a.out)
    if a.task.startswith("cl"):
        kw["use_smote"] = a.smote
    return kw
```

```python
def main() -> None:
    a = parse()
    df = attach_labels(load_data(a.data, a.sep), a.target, a.labels)
    run(df, target=a.target, task=a.task, trials=a.trials, **_run_kwargs(a))
```

```python
if __name__ == "__main__":
    main()
```

## `ml.py`

Тонкий фасад `run / run_clf / run_reg`.

```python
"""Совместимость: `import ml; ml.run/run_clf/run_reg(...)` — тонкий фасад над pipeline."""
```

```python
import paths
from pipeline import run, run_clf, run_reg
```

```python
__all__ = ["run", "run_clf", "run_reg"]
```

## Запуск

```bash
pip install -r requirements.txt
python main.py --data data.csv --target activity --task clf --labels labels.csv --sep "$" --trials 30
python main.py --data data.csv --target price --task reg --trials 30
```
