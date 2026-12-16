# 09_interpretation — Интерпретация

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `09_interpretation/interpretation.py`

Confusion/ROC, диагностика регрессии, permutation importance, SHAP, EBM global/local вклады.

```python
"""Интерпретация: мелкие функции графиков + тонкие run_* по задачам."""
```

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
import paths
from common import HAS_SHAP, RND, save
from metrics import metrics_clf, metrics_reg
```

```python
def _barh(series: pd.Series, title: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, max(3, len(series) * 0.35)))
    series.sort_values().plot.barh(ax=ax)
    ax.set_title(title)
    save(fig, path)
```

```python
def _preprocessor(pipe):
    return pipe[:-1] if hasattr(pipe, "__getitem__") else pipe.named_steps["pre"]
```

```python
def _feature_names(pre, Xt):
    if hasattr(pre, "get_feature_names_out"):
        return pre.get_feature_names_out()
    return [f"f{i}" for i in range(Xt.shape[1])]
```

```python
def transformed_features(pipe, Xte):
    """Признаки после препроцессора + имена."""
    try:
        pre = _preprocessor(pipe)
        Xt = pre.transform(Xte)
        return Xt, _feature_names(pre, Xt)
    except Exception:
        return None, None
```

```python
def plot_confusion_matrix(yte, pred, out="reports") -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax)
    save(fig, f"{out}/10_confusion.png")
```

```python
def plot_roc_curve(pipe, Xte, yte, out="reports") -> None:
    try:
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_estimator(pipe, Xte, yte, ax=ax)
        save(fig, f"{out}/11_roc.png")
    except Exception as e:
        print(f"[ROC] skip: {e}")
```

```python
def plot_regression_diagnostics(yte, pred, out="reports") -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(yte, pred, alpha=0.5)
    ax[0].plot([yte.min(), yte.max()], [yte.min(), yte.max()], "r--")
    ax[0].set(xlabel="true", ylabel="pred", title="Pred vs True")
    sns.residplot(x=pred, y=np.asarray(yte) - np.asarray(pred), ax=ax[1]); ax[1].set_title("Residuals")
    save(fig, f"{out}/10_regression.png")
```

```python
def permutation_scores(pipe, Xt, feat, yte, top: int = 15) -> pd.Series:
    r = permutation_importance(pipe[-1], Xt, yte, n_repeats=5, random_state=RND, n_jobs=-1)
    return pd.Series(r.importances_mean, index=feat).nlargest(top)
```

```python
def permutation_plot(pipe, Xt, feat, yte, out="reports") -> None:
    if Xt is None:
        return
    try:
        imp = permutation_scores(pipe, Xt, feat, yte)
        _barh(imp, "Permutation importance (top15)", f"{out}/12_permutation.png")
        print(f"[IMPORTANCE]\n{imp.head(10)}")
    except Exception as e:
        print(f"[IMPORTANCE] skip: {e}")
```

```python
def shap_values(pipe, Xt, n: int = 200):
    if not HAS_SHAP or Xt is None:
        return None
    import shap
    Xs = Xt[:min(n, len(Xt))]
    return shap.Explainer(pipe[-1], Xs)(Xs)
```

```python
def plot_shap_beeswarm(sv, out="reports") -> None:
    import shap
    fig = plt.figure(figsize=(8, 5)); shap.plots.beeswarm(sv, max_display=12, show=False)
    save(fig, f"{out}/13_shap_beeswarm.png")
```

```python
def plot_shap_bar(sv, out="reports") -> None:
    import shap
    fig = plt.figure(figsize=(7, 5)); shap.plots.bar(sv, max_display=12, show=False)
    save(fig, f"{out}/14_shap_bar.png")
```

```python
def shap_plots(pipe, Xt, out="reports") -> None:
    if not HAS_SHAP or Xt is None:
        return
    try:
        sv = shap_values(pipe, Xt)
        plot_shap_beeswarm(sv, out); plot_shap_bar(sv, out)
        print("[SHAP] saved beeswarm+bar")
    except Exception as e:
        print(f"[SHAP] skip: {e}")
```

```python
def _final_estimator(pipe):
    try:
        return pipe[-1]
    except Exception:
        return list(pipe.named_steps.values())[-1]
```

```python
def is_ebm(pipe) -> bool:
    try:
        return "ExplainableBoosting" in type(_final_estimator(pipe)).__name__
    except Exception:
        return False
```

```python
def ebm_global_scores(ebm) -> pd.Series:
    d = ebm.explain_global().data()
    return pd.Series(np.abs(np.asarray(d["scores"], dtype=float)), index=list(d["names"]))
```

```python
def _local_specific(spec):
    names = list(spec[0].get("names", [])) if spec else []
    scores = np.array([np.asarray(s.get("scores", []), dtype=float) for s in spec])
    return names, np.abs(scores).mean(axis=0)
```

```python
def _local_generic(d):
    names = list(d.get("names", []))
    scores = np.asarray(d.get("scores", []), dtype=float)
    return names, (np.abs(scores).mean(axis=0) if scores.ndim == 2 else np.abs(scores))
```

```python
def _local_data(loc):
    d = loc.data()
    return d if isinstance(d, dict) else (getattr(loc, "_internal_obj", {}) or {})
```

```python
def ebm_local_scores(ebm, Xs) -> pd.Series:
    d = _local_data(ebm.explain_local(Xs))
    names, m = _local_specific(d["specific"]) if "specific" in d else _local_generic(d)
    return pd.Series(m, index=names)
```

```python
def ebm_global_plot(pipe, out="reports", top: int = 15) -> None:
    if not is_ebm(pipe):
        return
    try:
        s = ebm_global_scores(_final_estimator(pipe)).nlargest(top)
        _barh(s, f"EBM global contributions (top{top})", f"{out}/17_ebm_global.png")
        print(f"[EBM-GLOBAL]\n{s.head(10)}")
    except Exception as e:
        print(f"[EBM-GLOBAL] skip: {e}")
```

```python
def ebm_local_plot(pipe, Xt, out="reports", n: int = 100, top: int = 15) -> None:
    if not is_ebm(pipe) or Xt is None:
        return
    try:
        Xs = Xt[:min(n, len(Xt))]
        s = ebm_local_scores(_final_estimator(pipe), Xs).nlargest(top)
        _barh(s, f"EBM local contributions (n={len(Xs)})", f"{out}/18_ebm_local.png")
        print(f"[EBM-LOCAL]\n{s.head(10)}")
    except Exception as e:
        print(f"[EBM-LOCAL] skip: {e}")
```

```python
def _importance_suite(pipe, Xte, yte, out="reports") -> None:
    Xt, feat = transformed_features(pipe, Xte)
    permutation_plot(pipe, Xt, feat, yte, out)
    shap_plots(pipe, Xt, out)
    ebm_global_plot(pipe, out)
    ebm_local_plot(pipe, Xt, out)
```

```python
def predict_clf(pipe, Xte):
    pred = pipe.predict(Xte)
    try:
        proba = pipe.predict_proba(Xte)
    except Exception:
        proba = None
    return pred, proba
```

```python
def plot_clf_suite(pipe, Xte, yte, pred, out="reports") -> None:
    plot_confusion_matrix(yte, pred, out)
    plot_roc_curve(pipe, Xte, yte, out)
    _importance_suite(pipe, Xte, yte, out)
```

```python
def interpret_clf(pipe, Xte, yte, out="reports") -> dict:
    pred, proba = predict_clf(pipe, Xte)
    metrics = metrics_clf(yte, pred, proba)
    plot_clf_suite(pipe, Xte, yte, pred, out)
    return metrics
```

```python
def interpret_reg(pipe, Xte, yte, out="reports") -> dict:
    pred = pipe.predict(Xte)
    metrics = metrics_reg(yte, pred)
    plot_regression_diagnostics(yte, pred, out)
    _importance_suite(pipe, Xte, yte, out)
    return metrics
```
