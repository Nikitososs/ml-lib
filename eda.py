"""EDA-примитивы: каждый — одна сетка графиков по ВСЕМ признакам. Год-метода нет.

pipeline вызывает их по одному (см. pipeline.run_clf/run_reg).
Имена файлов: 02_target, 03_dist, 04_box, 05_corr, 06_cat, 10_pair.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import save


def print_summary(df: pd.DataFrame, target: str, task: str) -> dict:
    """Текстовый summary: shape, dtypes, describe, баланс. Возвращает списки num/cat."""
    X = df.drop(columns=[target])
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    print(f"[EDA] shape={df.shape} | num={len(num)} cat={len(cat)} | target={target} | task={task}")
    print(f"[EDA] dtypes:\n{df.dtypes}\n\n[EDA] describe:\n{df.describe(include='all').T}\n")
    print(f"[EDA] target_nunique={df[target].nunique()} | duplicates={df.duplicated().sum()}")
    return {"num": num, "cat": cat}


def plot_target(df: pd.DataFrame, target: str, task: str, out="reports") -> None:
    """Распределение таргета: countplot (clf) или hist+kde (reg)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    if task == "clf":
        sns.countplot(x=df[target], ax=ax); ax.set_title("Target: class balance")
    else:
        sns.histplot(df[target].dropna(), kde=True, ax=ax); ax.set_title("Target: distribution")
    save(fig, f"{out}/02_target.png")


def plot_distributions(X: pd.DataFrame, out="reports") -> None:
    """Сетка hist+kde по ВСЕМ числовым признакам (по 4 в ряд)."""
    num = X.select_dtypes(include=np.number).columns.tolist()
    if not num:
        return
    n, cols = len(num), 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for a, c in zip(axes.flat, num):
        sns.histplot(X[c].dropna(), kde=True, ax=a); a.set_title(c)
    for a in axes.flat[n:]:
        a.axis("off")
    fig.suptitle("Distributions (all numeric)")
    save(fig, f"{out}/03_dist.png")


def plot_boxplots(X: pd.DataFrame, out="reports") -> None:
    """Сетка боксплотов по ВСЕМ числовым (превью выбросов)."""
    num = X.select_dtypes(include=np.number).columns.tolist()
    if not num:
        return
    n, cols = len(num), 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for a, c in zip(axes.flat, num):
        sns.boxplot(x=X[c].dropna(), ax=a); a.set_title(c)
    for a in axes.flat[n:]:
        a.axis("off")
    fig.suptitle("Boxplots (all numeric)")
    save(fig, f"{out}/04_box.png")


def plot_corr_heatmap(df: pd.DataFrame, target: str, out="reports") -> None:
    """Хитмап корреляций: все числовые + таргет."""
    num = df.select_dtypes(include=np.number).columns.tolist()
    cols = num if target in num else num + [target]
    if len(cols) < 2:
        return
    fig, ax = plt.subplots(figsize=(min(12, 1 + len(cols)), min(9, 1 + len(cols))))
    sns.heatmap(df[cols].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation heatmap")
    save(fig, f"{out}/05_corr.png")


def plot_categorical_bars(X: pd.DataFrame, out="reports") -> None:
    """Сетка барплотов топ-15 значений по ВСЕМ категориальным."""
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    if not cat:
        return
    n, cols = len(cat), 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3 * rows), squeeze=False)
    for a, c in zip(axes.flat, cat):
        X[c].value_counts().head(15).plot.bar(ax=a); a.set_title(f"Cat: {c}"); a.tick_params(axis="x", rotation=30)
    for a in axes.flat[n:]:
        a.axis("off")
    fig.suptitle("Categoricals (top15)")
    save(fig, f"{out}/06_cat.png")


def plot_pairplot(df: pd.DataFrame, target: str, task: str, out="reports", max_cols: int = 6) -> None:
    """Пэйрплот по числовым (первые max_cols), hue=таргет для clf. Сэмпл до 300 точек."""
    num = df.select_dtypes(include=np.number).columns.tolist()
    num = [c for c in num if c != target][:max_cols]
    if len(num) < 2:
        return
    d_all = df[num + [target]].dropna()
    d = d_all.sample(min(300, len(d_all)), random_state=42)
    kw = {"hue": target} if task == "clf" and d[target].nunique() <= 15 else {}
    g = sns.pairplot(d, diag_kind="kde", corner=True, **kw)
    g.fig.suptitle("Pairplot", y=1.02)
    save(g.fig, f"{out}/10_pair.png")
