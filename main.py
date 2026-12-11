"""Точка входа: полный CRISP-DM цикл (plain .py, без .ipynb).

Пример:
    python main.py --data data.csv --target churn --task clf --trials 50 --smote
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pipeline import run


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Universal ML pipeline (CRISP-DM, .py only, clf/reg)")
    p.add_argument("--data", required=True, help="CSV/Excel/Parquet с данными")
    p.add_argument("--target", required=True, help="Имя целевой колонки")
    p.add_argument("--task", default="clf", choices=["clf", "reg", "classification", "regression"])
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv", type=int, default=5, dest="cv_splits")
    p.add_argument("--smote", action="store_true", help="SMOTE для дисбаланса (только clf)")
    p.add_argument("--drop-anomalies", action="store_true")
    p.add_argument("--out", default="reports")
    p.add_argument("--sep", default=None)
    return p.parse_args()


def load_data(path: str, sep: str | None) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".csv":
        return pd.read_csv(p, sep=sep or ",")
    if p.suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(f"Неизвестный формат: {p.suffix}")


def main() -> None:
    a = parse()
    run(load_data(a.data, a.sep), target=a.target, task=a.task, trials=a.trials,
        test_size=a.test_size, cv_splits=a.cv_splits, use_smote=a.smote,
        drop_anomalies=a.drop_anomalies, out=a.out)


if __name__ == "__main__":
    main()
