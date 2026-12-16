# 10_pipeline — Пайплайн

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `10_pipeline/pipeline.py`

Цепочки мелких методов: EDA, подготовка, выбросы, выбор/тюнинг модели, тест, сохранение.

```python
"""Сборка решения: run_clf / run_reg — цепочки мелких методов."""
```

```python
from pathlib import Path
import joblib
import pandas as pd
import paths
from eda_methods import (plot_boxplots, plot_categorical_bars, plot_corr_heatmap,
                             plot_distributions, plot_mi_scores, plot_pairplot, plot_pca2d,
                             plot_target, print_summary)
from engineering import add_date_parts
from interpretation import interpret_clf, interpret_reg
from report import missing_report, plot_missing
from registry import get_models_clf, get_models_reg
from detection import drop_outliers, flag_outliers
from base import build_preprocessor_clf, build_preprocessor_reg
from splitting import split_clf, split_reg
from train import (cv_compare_clf, cv_compare_reg, final_pipe_clf, final_pipe_reg,
                            make_pipe_clf, make_pipe_reg, save_optuna_plots,
                            tune_optuna_clf, tune_optuna_reg)
```

```python
def _ensure_out(out):
    out = str(out); Path(out).mkdir(parents=True, exist_ok=True)
    return out
```

```python
def _result(task, cvtab, metrics, tune_name, res):
    return {"task": task, "cv": cvtab, "test": metrics, "model": tune_name, "params": res.get("params", {})}
```

```python
def _eda_dist_clf(df, target, out):
    X = df.drop(columns=[target])
    plot_target(df, target, "clf", out)
    plot_distributions(X, out)
    plot_boxplots(X, out)
    plot_corr_heatmap(df, target, out)
```

```python
def _eda_rel_clf(df, target, out):
    X = df.drop(columns=[target])
    plot_categorical_bars(X, out)
    plot_pairplot(df, target, "clf", out)
    plot_mi_scores(X, df[target], "clf", out)
    plot_pca2d(X, df[target], "clf", out)
```

```python
def eda_clf(df, target, out="reports"):
    print_summary(df, target, "clf")
    missing_report(df)
    plot_missing(df, out)
    _eda_dist_clf(df, target, out)
    _eda_rel_clf(df, target, out)
```

```python
def _eda_dist_reg(df, target, out):
    X = df.drop(columns=[target])
    plot_target(df, target, "reg", out)
    plot_distributions(X, out)
    plot_boxplots(X, out)
    plot_corr_heatmap(df, target, out)
```

```python
def _eda_rel_reg(df, target, out):
    X = df.drop(columns=[target])
    plot_categorical_bars(X, out)
    plot_pairplot(df, target, "reg", out)
    plot_mi_scores(X, df[target], "reg", out)
    plot_pca2d(X, df[target], "reg", out)
```

```python
def eda_reg(df, target, out="reports"):
    print_summary(df, target, "reg")
    missing_report(df)
    plot_missing(df, out)
    _eda_dist_reg(df, target, out)
    _eda_rel_reg(df, target, out)
```

```python
def prepare_clf(df, target, test_size):
    X = add_date_parts(df.drop(columns=[target]).copy())
    y = df[target].copy()
    pre, num, cat = build_preprocessor_clf(X)
    Xtr, Xte, ytr, yte = split_clf(X, y, test_size)
    return pre, num, Xtr, Xte, ytr, yte
```

```python
def prepare_reg(df, target, test_size):
    X = add_date_parts(df.drop(columns=[target]).copy())
    y = df[target].copy()
    pre, num, cat = build_preprocessor_reg(X)
    Xtr, Xte, ytr, yte = split_reg(X, y, test_size)
    return pre, num, Xtr, Xte, ytr, yte
```

```python
def anomaly_step(Xtr, ytr, num, out, drop_anomalies):
    if not num:
        return Xtr, ytr
    flags = flag_outliers(Xtr[num], out)
    return drop_outliers(Xtr, ytr, flags) if drop_anomalies else (Xtr, ytr)
```

```python
def _pipes_clf(pre, use_smote):
    return {n: make_pipe_clf(pre, m, use_smote) for n, m in get_models_clf().items()}
```

```python
def _pick_tune_clf(cvtab):
    cands = [m for m in cvtab["model"] if m != "dummy_clf"]
    return cands[0] if cands else cvtab.iloc[0]["model"]
```

```python
def select_clf(pre, Xtr, ytr, cv_splits, use_smote):
    cvtab = cv_compare_clf(_pipes_clf(pre, use_smote), Xtr, ytr, cv_splits)
    return cvtab, _pick_tune_clf(cvtab)
```

```python
def tune_clf(pre, Xtr, ytr, name, trials, use_smote, out):
    res = tune_optuna_clf(get_models_clf, pre, Xtr, ytr, name, trials, use_smote)
    if "study" in res:
        save_optuna_plots(res["study"], out)
    return res
```

```python
def _pipes_reg(pre):
    return {n: make_pipe_reg(pre, m) for n, m in get_models_reg().items()}
```

```python
def _pick_tune_reg(cvtab):
    cands = [m for m in cvtab["model"] if m not in ("dummy_reg", "linear_reg")]
    return cands[0] if cands else cvtab.iloc[0]["model"]
```

```python
def select_reg(pre, Xtr, ytr, cv_splits):
    cvtab = cv_compare_reg(_pipes_reg(pre), Xtr, ytr, cv_splits)
    return cvtab, _pick_tune_reg(cvtab)
```

```python
def tune_reg(pre, Xtr, ytr, name, trials, out):
    res = tune_optuna_reg(get_models_reg, pre, Xtr, ytr, name, trials)
    if "study" in res:
        save_optuna_plots(res["study"], out)
    return res
```

```python
def save_run(out, pipe, cvtab):
    joblib.dump(pipe, f"{out}/model.joblib")
    cvtab.to_csv(f"{out}/cv_results.csv", index=False)
    print(f"[SAVE] model.joblib + plots -> {Path(out).resolve()}")
```

```python
def run_clf(df: pd.DataFrame, target: str, test_size=0.2, cv_splits=5, trials=30,
            use_smote=False, drop_anomalies=False, out="reports") -> dict:
    out = _ensure_out(out)
    eda_clf(df, target, out)
    pre, num, Xtr, Xte, ytr, yte = prepare_clf(df, target, test_size)
    Xtr, ytr = anomaly_step(Xtr, ytr, num, out, drop_anomalies)
    cvtab, tune_name = select_clf(pre, Xtr, ytr, cv_splits, use_smote)
    res = tune_clf(pre, Xtr, ytr, tune_name, trials, use_smote, out)
    pipe = final_pipe_clf(get_models_clf, pre, tune_name, res, Xtr, ytr, use_smote)
    metrics = interpret_clf(pipe, Xte, yte, out)
    save_run(out, pipe, cvtab)
    return _result("clf", cvtab, metrics, tune_name, res)
```

```python
def run_reg(df: pd.DataFrame, target: str, test_size=0.2, cv_splits=5, trials=30,
            drop_anomalies=False, out="reports") -> dict:
    out = _ensure_out(out)
    eda_reg(df, target, out)
    pre, num, Xtr, Xte, ytr, yte = prepare_reg(df, target, test_size)
    Xtr, ytr = anomaly_step(Xtr, ytr, num, out, drop_anomalies)
    cvtab, tune_name = select_reg(pre, Xtr, ytr, cv_splits)
    res = tune_reg(pre, Xtr, ytr, tune_name, trials, out)
    pipe = final_pipe_reg(get_models_reg, pre, tune_name, res, Xtr, ytr)
    metrics = interpret_reg(pipe, Xte, yte, out)
    save_run(out, pipe, cvtab)
    return _result("reg", cvtab, metrics, tune_name, res)
```

```python
def run(df: pd.DataFrame, target: str, task: str, **kw) -> dict:
    """Явный диспетчер: task='clf' или 'reg'."""
    assert task in ("clf", "reg", "classification", "regression"), "task must be clf/reg"
    t = "clf" if task.startswith("cl") else "reg"
    print(f"[TASK] {t}")
    return run_clf(df, target, **kw) if t == "clf" else run_reg(df, target, **kw)
```
