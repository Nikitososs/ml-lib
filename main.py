"""Точка входа: полный CRISP-DM цикл (plain .py, без .ipynb).

Пример:
    python main.py --data data.csv --target churn --task clf --trials 50 --smote
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pipeline.pipeline import run


def _base_parser():
    p = argparse.ArgumentParser(description="Universal ML pipeline (CRISP-DM, clf/reg)")
    p.add_argument("--data", required=True, help="CSV/Excel/Parquet с данными")
    p.add_argument("--target", required=True, help="Имя целевой колонки")
    p.add_argument("--task", default="clf", choices=["clf", "reg", "classification", "regression"])
    p.add_argument("--labels", default=None, help="Отдельный CSV с таргетом (по порядку строк)")
    return p


def _run_parser(p):
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv", type=int, default=5, dest="cv_splits")
    p.add_argument("--smote", action="store_true", help="SMOTE (только clf)")
    p.add_argument("--drop-anomalies", action="store_true")
    p.add_argument("--out", default="reports")
    p.add_argument("--sep", default=None)
    return p


def parse() -> argparse.Namespace:
    return _run_parser(_base_parser()).parse_args()


def load_data(path: str, sep: str | None) -> pd.DataFrame:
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


def _run_kwargs(a) -> dict:
    kw = dict(test_size=a.test_size, cv_splits=a.cv_splits,
              drop_anomalies=a.drop_anomalies, out=a.out)
    if a.task.startswith("cl"):
        kw["use_smote"] = a.smote
    return kw


def main() -> None:
    a = parse()
    df = attach_labels(load_data(a.data, a.sep), a.target, a.labels)
    run(df, target=a.target, task=a.task, trials=a.trials, **_run_kwargs(a))


if __name__ == "__main__":
    main()
