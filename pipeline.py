"""Сборка решения: run_clf / run_reg — явная цепочка мелких методов, без скрытых хелперов.

Каждая строка ниже = одна ячейка ноутбука (копипаст). Постфиксы _clf/_reg везде.
"""
from pathlib import Path

import joblib
import pandas as pd

from eda_methods import (plot_boxplots, plot_categorical_bars, plot_corr_heatmap,
                         plot_distributions, plot_mi_scores, plot_pairplot, plot_pca2d,
                         plot_target, print_summary)
from features import add_date_parts, build_preprocessor_clf, build_preprocessor_reg
from interpretation import interpret_clf, interpret_reg
from missing import missing_report, plot_missing
from models import get_models_clf, get_models_reg
from optuna_configs import apply_params
from outliers import flags_matrix, isolation_flags, plot_anomalies
from train import (cv_compare, make_pipe_clf, make_pipe_reg, save_optuna_plots, split_clf,
                   split_reg, tune_optuna)


def run_clf(df: pd.DataFrame, target: str, test_size=0.2, cv_splits=5, trials=30,
            use_smote=False, drop_anomalies=False, out="reports") -> dict:
    out = str(out); Path(out).mkdir(parents=True, exist_ok=True)
    # --- EDA: каждая строка отдельная ячейка ---
    print_summary(df, target, "clf")
    missing_report(df)
    plot_missing(df, out)
    X = df.drop(columns=[target])
    plot_target(df, target, "clf", out)
    plot_distributions(X, out)
    plot_boxplots(X, out)
    plot_corr_heatmap(df, target, out)
    plot_categorical_bars(X, out)
    plot_pairplot(df, target, "clf", out)
    plot_mi_scores(X, df[target], "clf", out)
    plot_pca2d(X, df[target], "clf", out)
    # --- признаки + сплит ---
    X = add_date_parts(df.drop(columns=[target]).copy()); y = df[target].copy()
    pre, num, cat = build_preprocessor_clf(X)
    Xtr, Xte, ytr, yte = split_clf(X, y, test_size)
    # --- выбросы train-only + матрица флагов ---
    if num:
        filled = Xtr[num].fillna(Xtr[num].median(numeric_only=True))
        flags = isolation_flags(filled)
        plot_anomalies(Xtr[num], flags, out)
        m = flags_matrix(Xtr[num]); m.to_csv(f"{out}/07_flags_matrix.csv")
        print(f"[FLAGS]\n{m.sum()}")
        if drop_anomalies:
            keep = flags == 1
            Xtr, ytr = Xtr.iloc[keep], ytr.iloc[keep]
    # --- обучение: CV всех моделей, Optuna топ-1, финал ---
    pipes = {n: make_pipe_clf(pre, m_, use_smote) for n, m_ in get_models_clf().items()}
    cvtab = cv_compare(pipes, Xtr, ytr, "clf", cv_splits)
    tune_name = next((r for r in cvtab["model"] if r != "dummy_clf"), cvtab.iloc[0]["model"])
    res = tune_optuna(get_models_clf, pre, Xtr, ytr, tune_name, "clf", trials, use_smote)
    if "study" in res:
        save_optuna_plots(res["study"], out)
    if res.get("best_model") is not None:
        pipe = res["best_model"]  # уже отрефичен на всём train внутри optuna_call
    else:
        final = apply_params(get_models_clf()[tune_name], tune_name, res.get("params", {}))
        pipe = make_pipe_clf(pre, final, use_smote)
        pipe.fit(Xtr, ytr)
    metrics = interpret_clf(pipe, Xte, yte, out)
    joblib.dump(pipe, f"{out}/model.joblib"); cvtab.to_csv(f"{out}/cv_results.csv", index=False)
    print(f"[SAVE] model.joblib + plots -> {Path(out).resolve()}")
    return {"task": "clf", "cv": cvtab, "test": metrics, "model": tune_name, "params": res.get("params", {})}


def run_reg(df: pd.DataFrame, target: str, test_size=0.2, cv_splits=5, trials=30,
            drop_anomalies=False, out="reports") -> dict:
    out = str(out); Path(out).mkdir(parents=True, exist_ok=True)
    # --- EDA: каждая строка отдельная ячейка ---
    print_summary(df, target, "reg")
    missing_report(df)
    plot_missing(df, out)
    X = df.drop(columns=[target])
    plot_target(df, target, "reg", out)
    plot_distributions(X, out)
    plot_boxplots(X, out)
    plot_corr_heatmap(df, target, out)
    plot_categorical_bars(X, out)
    plot_pairplot(df, target, "reg", out)
    plot_mi_scores(X, df[target], "reg", out)
    plot_pca2d(X, df[target], "reg", out)
    # --- признаки + сплит ---
    X = add_date_parts(df.drop(columns=[target]).copy()); y = df[target].copy()
    pre, num, cat = build_preprocessor_reg(X)
    Xtr, Xte, ytr, yte = split_reg(X, y, test_size)
    # --- выбросы train-only + матрица флагов ---
    if num:
        filled = Xtr[num].fillna(Xtr[num].median(numeric_only=True))
        flags = isolation_flags(filled)
        plot_anomalies(Xtr[num], flags, out)
        m = flags_matrix(Xtr[num]); m.to_csv(f"{out}/07_flags_matrix.csv")
        print(f"[FLAGS]\n{m.sum()}")
        if drop_anomalies:
            keep = flags == 1
            Xtr, ytr = Xtr.iloc[keep], ytr.iloc[keep]
    # --- обучение: CV всех моделей, Optuna топ-1, финал ---
    pipes = {n: make_pipe_reg(pre, m_) for n, m_ in get_models_reg().items()}
    cvtab = cv_compare(pipes, Xtr, ytr, "reg", cv_splits)
    tune_name = next((r for r in cvtab["model"] if r not in ("dummy_reg", "linear_reg")), cvtab.iloc[0]["model"])
    res = tune_optuna(get_models_reg, pre, Xtr, ytr, tune_name, "reg", trials)
    if "study" in res:
        save_optuna_plots(res["study"], out)
    if res.get("best_model") is not None:
        pipe = res["best_model"]  # уже отрефичен на всём train внутри optuna_call
    else:
        final = apply_params(get_models_reg()[tune_name], tune_name, res.get("params", {}))
        pipe = make_pipe_reg(pre, final)
        pipe.fit(Xtr, ytr)
    metrics = interpret_reg(pipe, Xte, yte, out)
    joblib.dump(pipe, f"{out}/model.joblib"); cvtab.to_csv(f"{out}/cv_results.csv", index=False)
    print(f"[SAVE] model.joblib + plots -> {Path(out).resolve()}")
    return {"task": "reg", "cv": cvtab, "test": metrics, "model": tune_name, "params": res.get("params", {})}


def run(df: pd.DataFrame, target: str, task: str, **kw) -> dict:
    """Явный диспетчер: task='clf' или 'reg'. Без автоопределения."""
    assert task in ("clf", "reg", "classification", "regression"), "task must be clf/reg"
    t = "clf" if task.startswith("cl") else "reg"
    print(f"[TASK] {t}")
    return run_clf(df, target, **kw) if t == "clf" else run_reg(df, target, **kw)
