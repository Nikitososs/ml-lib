# 07_training — Обучение

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `07_training/train.py`

Пайпы, CV-сравнение, Optuna-тюнинг, рефит лучшей модели, сохранение графиков Optuna.

```python
"""Обучение: CV, Optuna, финальный fit — всё мелкими функциями."""
```

```python
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
import paths
from common import HAS_IMB, HAS_OPT, RND, save
from optuna_configs import NO_TUNE, apply_params, budget, suggest
```

```python
SCORING_CLF = "f1_weighted"
```

```python
SCORING_REG = "neg_root_mean_squared_error"
```

```python
def _smote_clf():
    if not HAS_IMB:
        return None
    from imblearn.over_sampling import SMOTE
    return SMOTE(random_state=RND)
```

```python
def make_pipe_clf(pre, model, use_smote=False):
    sm = _smote_clf() if use_smote else None
    if sm is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline([("pre", pre), ("sm", sm), ("clf", model)])
    return Pipeline([("pre", pre), ("clf", model)])
```

```python
def make_pipe_reg(pre, model):
    return Pipeline([("pre", pre), ("reg", model)])
```

```python
def _cv_score(pipe, X, y, cv, scoring):
    s = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return s["test_score"].mean(), s["test_score"].std()
```

```python
def _cv_table(rows) -> pd.DataFrame:
    tab = pd.DataFrame(rows, columns=["model", "cv_mean", "cv_std"])
    return tab.sort_values("cv_mean", ascending=False)
```

```python
def _print_cv(tab: pd.DataFrame, scoring: str) -> pd.DataFrame:
    print(f"[CV:{scoring}]\n{tab}\n")
    return tab
```

```python
def cv_compare_clf(pipes, Xtr, ytr, cv_splits=5) -> pd.DataFrame:
    cv = StratifiedKFold(cv_splits, shuffle=True, random_state=RND)
    rows = [(n, *_cv_score(p, Xtr, ytr, cv, SCORING_CLF)) for n, p in pipes.items()]
    return _print_cv(_cv_table(rows), SCORING_CLF)
```

```python
def cv_compare_reg(pipes, Xtr, ytr, cv_splits=5) -> pd.DataFrame:
    cv = KFold(cv_splits, shuffle=True, random_state=RND)
    rows = [(n, *_cv_score(p, Xtr, ytr, cv, SCORING_REG)) for n, p in pipes.items()]
    return _print_cv(_cv_table(rows), SCORING_REG)
```

```python
def _objective_clf(models_fn, pre, Xtr, ytr, name, use_smote=False):
    def objective(trial):
        model = apply_params(models_fn()[name], suggest(trial, name))
        return _cv_score(make_pipe_clf(pre, model, use_smote), Xtr, ytr, 3, SCORING_CLF)[0]
    return objective
```

```python
def _objective_reg(models_fn, pre, Xtr, ytr, name):
    def objective(trial):
        model = apply_params(models_fn()[name], suggest(trial, name))
        return _cv_score(make_pipe_reg(pre, model), Xtr, ytr, 3, SCORING_REG)[0]
    return objective
```

```python
def _run_study(objective, n_trials: int):
    import time
    import optuna
    t0 = time.time()
    st = optuna.create_study(direction="maximize")
    st.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return st, time.time() - t0
```

```python
def _print_optuna(name, st, dt, n) -> None:
    print(f"[OPTUNA] {name} best={st.best_value:.4f} params={st.best_params} time={dt:.1f}s trials={n}")
```

```python
def refit_best_clf(models_fn, pre, name, params, Xtr, ytr, use_smote=False):
    model = apply_params(models_fn()[name], params)
    pipe = make_pipe_clf(pre, model, use_smote)
    pipe.fit(Xtr, ytr)
    return pipe
```

```python
def refit_best_reg(models_fn, pre, name, params, Xtr, ytr):
    model = apply_params(models_fn()[name], params)
    pipe = make_pipe_reg(pre, model)
    pipe.fit(Xtr, ytr)
    return pipe
```

```python
def tune_optuna_clf(models_fn, pre, Xtr, ytr, name, trials, use_smote=False) -> dict:
    if not HAS_OPT or trials <= 0 or name in NO_TUNE:
        return {}
    n = budget(name, trials)
    st, dt = _run_study(_objective_clf(models_fn, pre, Xtr, ytr, name, use_smote), n)
    _print_optuna(name, st, dt, n)
    best = refit_best_clf(models_fn, pre, name, st.best_params, Xtr, ytr, use_smote)
    return {"params": st.best_params, "study": st, "best_model": best}
```

```python
def tune_optuna_reg(models_fn, pre, Xtr, ytr, name, trials) -> dict:
    if not HAS_OPT or trials <= 0 or name in NO_TUNE:
        return {}
    n = budget(name, trials)
    st, dt = _run_study(_objective_reg(models_fn, pre, Xtr, ytr, name), n)
    _print_optuna(name, st, dt, n)
    best = refit_best_reg(models_fn, pre, name, st.best_params, Xtr, ytr)
    return {"params": st.best_params, "study": st, "best_model": best}
```

```python
def final_pipe_clf(models_fn, pre, name, res, Xtr, ytr, use_smote=False):
    if res.get("best_model") is not None:
        return res["best_model"]
    return refit_best_clf(models_fn, pre, name, res.get("params", {}), Xtr, ytr, use_smote)
```

```python
def final_pipe_reg(models_fn, pre, name, res, Xtr, ytr):
    if res.get("best_model") is not None:
        return res["best_model"]
    return refit_best_reg(models_fn, pre, name, res.get("params", {}), Xtr, ytr)
```

```python
def save_optuna_hist(study, out: str) -> None:
    try:
        import optuna.visualization.matplotlib as ovm
        save(ovm.plot_optimization_history(study), f"{out}/08_optuna_hist.png")
    except Exception as e:
        print(f"[OPTUNA-PLOT] skip: {e}")
```

```python
def save_optuna_params(study, out: str) -> None:
    try:
        import optuna.visualization.matplotlib as ovm
        save(ovm.plot_param_importances(study), f"{out}/09_optuna_params.png")
    except Exception as e:
        print(f"[OPTUNA-PLOT] skip: {e}")
```

```python
def save_optuna_plots(study, out: str) -> None:
    save_optuna_hist(study, out)
    save_optuna_params(study, out)
```
