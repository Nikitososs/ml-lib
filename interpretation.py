"""Интерпретация: мелкие функции графиков + тонкие run_* по задачам.

plot_confusion_matrix / plot_roc_curve / plot_regression_diagnostics /
permutation_plot / shap_plots / ebm_global_plot / ebm_local_plot — каждая один артефакт.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from common import HAS_SHAP, RND, save
from metrics import metrics_clf, metrics_reg


def transformed_features(pipe, Xte):
    """Признаки после препроцессора + имена (для permutation/SHAP)."""
    try:
        pre = pipe[:-1] if hasattr(pipe, "__getitem__") else pipe.named_steps["pre"]
        Xt = pre.transform(Xte)
        feat = pre.get_feature_names_out() if hasattr(pre, "get_feature_names_out") else [f"f{i}" for i in range(Xt.shape[1])]
        return Xt, feat
    except Exception:
        return None, None


def plot_confusion_matrix(yte, pred, out="reports") -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax)
    save(fig, f"{out}/10_confusion.png")


def plot_roc_curve(pipe, Xte, yte, out="reports") -> None:
    try:
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_estimator(pipe, Xte, yte, ax=ax)
        save(fig, f"{out}/11_roc.png")
    except Exception as e:
        print(f"[ROC] skip: {e}")


def plot_regression_diagnostics(yte, pred, out="reports") -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(yte, pred, alpha=0.5)
    ax[0].plot([yte.min(), yte.max()], [yte.min(), yte.max()], "r--")
    ax[0].set(xlabel="true", ylabel="pred", title="Pred vs True")
    sns.residplot(x=pred, y=np.asarray(yte) - np.asarray(pred), ax=ax[1]); ax[1].set_title("Residuals")
    save(fig, f"{out}/10_regression.png")


def permutation_plot(pipe, Xt, feat, yte, out="reports") -> None:
    try:
        if Xt is None:
            return
        r = permutation_importance(pipe[-1], Xt, yte, n_repeats=5, random_state=RND, n_jobs=-1)
        imp = pd.Series(r.importances_mean, index=feat).sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(7, 5))
        imp.sort_values().plot.barh(ax=ax); ax.set_title("Permutation importance (top15)")
        save(fig, f"{out}/12_permutation.png")
        print(f"[IMPORTANCE]\n{imp.head(10)}")
    except Exception as e:
        print(f"[IMPORTANCE] skip: {e}")


def shap_plots(pipe, Xt, out="reports") -> None:
    if not HAS_SHAP or Xt is None:
        return
    try:
        import shap
        Xs = Xt[:min(200, len(Xt))]
        sv = shap.Explainer(pipe[-1], Xs)(Xs)
        fig = plt.figure(figsize=(8, 5)); shap.plots.beeswarm(sv, max_display=12, show=False)
        save(fig, f"{out}/13_shap_beeswarm.png")
        fig = plt.figure(figsize=(7, 5)); shap.plots.bar(sv, max_display=12, show=False)
        save(fig, f"{out}/14_shap_bar.png")
        print("[SHAP] saved beeswarm+bar")
    except Exception as e:
        print(f"[SHAP] skip: {e}")


def _final_estimator(pipe):
    """Модель — последний шаг пайпа (работает и для ImbPipeline)."""
    try:
        return pipe[-1]
    except Exception:
        return list(pipe.named_steps.values())[-1]


def is_ebm(pipe) -> bool:
    """EBM ли в конце пайпа (нативные вклады вместо/вместе SHAP)."""
    try:
        return "ExplainableBoosting" in type(_final_estimator(pipe)).__name__
    except Exception:
        return False


def ebm_global_plot(pipe, feat, out="reports") -> None:
    """Вклады EBM: explain_global -> средний |вклад| термов (glassbox)."""
    if not is_ebm(pipe):
        return
    try:
        g = _final_estimator(pipe).explain_global()
        d = g.data()
        names = list(d.get("names", []))
        scores = np.asarray(d.get("scores", []), dtype=float)
        order = np.argsort(np.abs(scores))[::-1][:15]
        labels = [names[i] if i < len(names) else (list(feat)[i] if feat is not None and i < len(feat) else f"f{i}")
                  for i in order]
        s = pd.Series(np.abs(scores[order]), index=labels).sort_values()
        fig, ax = plt.subplots(figsize=(7, max(3, len(s) * 0.35)))
        s.plot.barh(ax=ax); ax.set_title("EBM global contributions (mean |term| top15)")
        save(fig, f"{out}/17_ebm_global.png")
        print(f"[EBM-GLOBAL]\n{s.sort_values(ascending=False).head(10)}")
    except Exception as e:
        print(f"[EBM-GLOBAL] skip: {e}")


def ebm_local_plot(pipe, Xt, feat, out="reports", n: int = 100) -> None:
    """Вклады EBM на объектах: explain_local -> средний |вклад| по сэмплу."""
    if not is_ebm(pipe) or Xt is None:
        return
    try:
        ebm = _final_estimator(pipe)
        Xs = Xt[:min(n, len(Xt))]
        loc = ebm.explain_local(Xs)
        d = loc.data()
        if not isinstance(d, dict):  # interpret 0.7.x: local лежит во внутреннем dict
            d = getattr(loc, "_internal_obj", {}) or {}
        if "specific" in d:  # per-sample dicts: [{names, scores, ...}]
            spec = d["specific"]
            names = list(spec[0].get("names", [])) if spec else []
            scores = np.array([np.asarray(s.get("scores", []), dtype=float) for s in spec])
            m = np.abs(scores).mean(axis=0)
        else:
            names = list(d.get("names", []))
            scores = np.asarray(d.get("scores", []), dtype=float)
            m = np.abs(scores).mean(axis=0) if scores.ndim == 2 else np.abs(scores)
        order = np.argsort(m)[::-1][:15]
        labels = [names[i] if i < len(names) else (list(feat)[i] if feat is not None and i < len(feat) else f"f{i}")
                  for i in order]
        s = pd.Series(m[order], index=labels).sort_values()
        fig, ax = plt.subplots(figsize=(7, max(3, len(s) * 0.35)))
        s.plot.barh(ax=ax); ax.set_title(f"EBM local contributions (mean |term|, n={len(Xs)})")
        save(fig, f"{out}/18_ebm_local.png")
        print(f"[EBM-LOCAL]\n{s.sort_values(ascending=False).head(10)}")
    except Exception as e:
        print(f"[EBM-LOCAL] skip: {e}")


def interpret_clf(pipe, Xte, yte, out="reports") -> dict:
    pred = pipe.predict(Xte)
    try:
        proba = pipe.predict_proba(Xte)
    except Exception:
        proba = None
    metrics = metrics_clf(yte, pred, proba)
    plot_confusion_matrix(yte, pred, out)
    plot_roc_curve(pipe, Xte, yte, out)
    Xt, feat = transformed_features(pipe, Xte)
    permutation_plot(pipe, Xt, feat, yte, out)
    shap_plots(pipe, Xt, out)
    ebm_global_plot(pipe, feat, out)
    ebm_local_plot(pipe, Xt, feat, out)
    return metrics


def interpret_reg(pipe, Xte, yte, out="reports") -> dict:
    pred = pipe.predict(Xte)
    metrics = metrics_reg(yte, pred)
    plot_regression_diagnostics(yte, pred, out)
    Xt, feat = transformed_features(pipe, Xte)
    permutation_plot(pipe, Xt, feat, yte, out)
    shap_plots(pipe, Xt, out)
    ebm_global_plot(pipe, feat, out)
    ebm_local_plot(pipe, Xt, feat, out)
    return metrics
