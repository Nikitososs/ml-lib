"""Интерпретация: мелкие функции графиков + тонкие run_* по задачам.

plot_confusion_matrix / plot_roc_curve / plot_regression_diagnostics /
permutation_plot / shap_plots — каждая один артефакт.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
                             mean_absolute_error, r2_score, root_mean_squared_error)

from common import HAS_SHAP, RND, save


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


def interpret_clf(pipe, Xte, yte, out="reports") -> dict:
    pred = pipe.predict(Xte)
    metrics = {"accuracy": accuracy_score(yte, pred), "f1_weighted": f1_score(yte, pred, average="weighted")}
    print(f"[TEST] {metrics}")
    plot_confusion_matrix(yte, pred, out)
    plot_roc_curve(pipe, Xte, yte, out)
    Xt, feat = transformed_features(pipe, Xte)
    permutation_plot(pipe, Xt, feat, yte, out)
    shap_plots(pipe, Xt, out)
    return metrics


def interpret_reg(pipe, Xte, yte, out="reports") -> dict:
    pred = pipe.predict(Xte)
    metrics = {"rmse": root_mean_squared_error(yte, pred), "mae": mean_absolute_error(yte, pred), "r2": r2_score(yte, pred)}
    print(f"[TEST] {metrics}")
    plot_regression_diagnostics(yte, pred, out)
    Xt, feat = transformed_features(pipe, Xte)
    permutation_plot(pipe, Xt, feat, yte, out)
    shap_plots(pipe, Xt, out)
    return metrics
