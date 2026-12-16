"""Загрузка данных и присоединение таргета."""
from pathlib import Path

import pandas as pd


def load_data(path: str, sep: str | None = None) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".csv":
        return pd.read_csv(p, sep=sep or ",")
    if p.suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(f"Неизвестный формат: {p.suffix}")


def attach_labels(df: pd.DataFrame, target: str, path: str | None) -> pd.DataFrame:
    if not path:
        return df
    labels = pd.read_csv(path).iloc[:, 0]
    if len(labels) != len(df):
        raise ValueError(f"labels: {len(labels)} строк != data: {len(df)}")
    df[target] = labels.values
    return df
