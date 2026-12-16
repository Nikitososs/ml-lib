"""EDA-примитивы: каждый — одна сетка графиков по ВСЕМ признакам. Год-метода нет.

Дополнительно: mi_scores/plot_mi_scores, pca_embedding/plot_pca2d.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import save


def num_cols(X: pd.DataFrame) -> list:
    return X.select_dtypes(include=np.number).columns.tolist()


def cat_cols(X: pd.DataFrame) -> list:
    return X.select_dtypes(exclude=np.number).columns.tolist()


def _grid_axes(n: int, ncols: int, w: float, h: float):
    rows = max(1, (n + ncols - 1) // ncols)
    fig, axes = plt.subplots(rows, ncols, figsize=(w * ncols, h * rows), squeeze=False)
    return fig, axes


def _hide_empty(axes, n: int) -> None:
    for a in axes.flat[n:]:
        a.axis("off")


def print_summary(df: pd.DataFrame, target: str, task: str) -> dict:
    """Текстовый summary: shape, dtypes, describe, баланс."""
    X = df.drop(columns=[target])
    num, cat = num_cols(X), cat_cols(X)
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
    """Сетка hist+kde по ВСЕМ числовым признакам."""
    num = num_cols(X)
    if not num:
        return
    fig, axes = _grid_axes(len(num), 4, 4, 3)
    for a, c in zip(axes.flat, num):
        sns.histplot(X[c].dropna(), kde=True, ax=a); a.set_title(c)
    _hide_empty(axes, len(num))
    fig.suptitle("Distributions (all numeric)")
    save(fig, f"{out}/03_dist.png")


def plot_boxplots(X: pd.DataFrame, out="reports") -> None:
    """Сетка боксплотов по ВСЕМ числовым."""
    num = num_cols(X)
    if not num:
        return
    fig, axes = _grid_axes(len(num), 4, 4, 3)
    for a, c in zip(axes.flat, num):
        sns.boxplot(x=X[c].dropna(), ax=a); a.set_title(c)
    _hide_empty(axes, len(num))
    fig.suptitle("Boxplots (all numeric)")
    save(fig, f"{out}/04_box.png")


def plot_corr_heatmap(df: pd.DataFrame, target: str, out="reports") -> None:
    """Хитмап корреляций: все числовые + таргет."""
    num = num_cols(df)
    cols = num if target in num else num + [target]
    if len(cols) < 2:
        return
    fig, ax = plt.subplots(figsize=(min(12, 1 + len(cols)), min(9, 1 + len(cols))))
    sns.heatmap(df[cols].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation heatmap")
    save(fig, f"{out}/05_corr.png")


def plot_categorical_bars(X: pd.DataFrame, out="reports") -> None:
    """Сетка барплотов топ-15 по ВСЕМ категориальным."""
    cat = cat_cols(X)
    if not cat:
        return
    fig, axes = _grid_axes(len(cat), 2, 7, 3)
    for a, c in zip(axes.flat, cat):
        X[c].value_counts().head(15).plot.bar(ax=a)
        a.set_title(f"Cat: {c}"); a.tick_params(axis="x", rotation=30)
    _hide_empty(axes, len(cat))
    fig.suptitle("Categoricals (top15)")
    save(fig, f"{out}/06_cat.png")


def plot_pairplot(df: pd.DataFrame, target: str, task: str, out="reports", max_cols: int = 6) -> None:
    """Пэйрплот по числовым (первые max_cols), hue=таргет для clf."""
    num = [c for c in num_cols(df) if c != target][:max_cols]
    if len(num) < 2:
        return
    d_all = df[num + [target]].dropna()
    d = d_all.sample(min(300, len(d_all)), random_state=42)
    kw = {"hue": target} if task == "clf" and d[target].nunique() <= 15 else {}
    g = sns.pairplot(d, diag_kind="kde", corner=True, **kw)
    g.fig.suptitle("Pairplot", y=1.02)
    save(g.fig, f"{out}/10_pair.png")


def _impute_for_mi(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy()
    for c in num_cols(df):
        df[c] = df[c].fillna(df[c].median())
    for c in cat_cols(df):
        df[c] = pd.factorize(df[c].fillna("NA"))[0]
    return df


def mi_scores(X: pd.DataFrame, y: pd.Series, task: str) -> pd.Series:
    """Mutual information каждого признака с таргетом."""
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
    mask = pd.Series(y).notna().values
    fn = mutual_info_classif if task == "clf" else mutual_info_regression
    mi = fn(_impute_for_mi(X).values[mask], pd.Series(y).values[mask], random_state=42)
    return pd.Series(mi, index=X.columns)


def plot_mi_scores(X: pd.DataFrame, y: pd.Series, task: str, out="reports", top: int = 20) -> None:
    """Барплот Mutual information (топ признаков)."""
    s = mi_scores(X, y, task).sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(7, max(3, len(s) * 0.3)))
    s.sort_values().plot.barh(ax=ax); ax.set_title(f"Mutual information (top{len(s)})")
    save(fig, f"{out}/15_mi.png")
    print(f"[MI]\n{s.head(10)}")


def pca_embedding(X: pd.DataFrame) -> np.ndarray | None:
    """2D PCA-вложение (None, если числовых мало)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Xn = X.select_dtypes(include=np.number).dropna(axis=1, how="all")
    Xn = Xn.fillna(Xn.median(numeric_only=True))
    if Xn.shape[1] < 2 or len(Xn) < 10:
        return None
    return PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(Xn.values))


def _pca_scatter_clf(ax, Z, y) -> None:
    yv = pd.Series(y).values
    for cls in pd.unique(pd.Series(y).dropna().values)[:15]:
        ax.scatter(Z[yv == cls, 0], Z[yv == cls, 1], s=10, alpha=0.6, label=str(cls))
    ax.legend(markerscale=3, fontsize=8)


def _pca_scatter_reg(ax, Z, y) -> None:
    sc = ax.scatter(Z[:, 0], Z[:, 1], s=10, alpha=0.6, c=pd.Series(y).fillna(0).values, cmap="coolwarm")
    plt.colorbar(sc, ax=ax)


def plot_pca2d(X: pd.DataFrame, y: pd.Series, task: str, out="reports") -> None:
    """PCA 2D scatter, hue=таргет."""
    Z = pca_embedding(X)
    if Z is None:
        print("[PCA] skip: мало числовых признаков")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    (_pca_scatter_clf if task == "clf" else _pca_scatter_reg)(ax, Z, y)
    ax.set_title("PCA 2D"); ax.set(xlabel="PC1", ylabel="PC2")
    save(fig, f"{out}/16_pca.png")
