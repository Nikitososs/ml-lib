"""Пропуски: отчёт + визуализация (как в mls4/DOTA — только диагностика, без утечек)."""
import matplotlib.pyplot as plt
import pandas as pd

from common import HAS_MSNO, save


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Таблица пропусков по столбцам: count + доля %."""
    rep = pd.DataFrame({"пропусков": df.isna().sum(), "доля, %": (df.isna().mean() * 100).round(2)})
    print(f"[MISSING]\n{rep[rep['пропусков'] > 0]}\nдубликатов={df.duplicated().sum()}")
    return rep


def plot_missing(df: pd.DataFrame, out="reports") -> None:
    """Матрица + bar пропусков (missingno, иначе fallback на pandas)."""
    if df.isna().sum().sum() == 0:
        return
    if HAS_MSNO:
        import missingno as msno
        fig, ax = plt.subplots(2, 1, figsize=(10, 7))
        msno.matrix(df, ax=ax[0]); msno.bar(df, ax=ax[1]); fig.suptitle("Missing values")
        save(fig, f"{out}/01_missing.png")
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        df.isna().mean().sort_values().plot.barh(ax=ax); ax.set_title("Missing rate")
        save(fig, f"{out}/01_missing.png")
