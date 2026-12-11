"""Точка входа: полный CRISP-DM цикл одним вызовом (plain .py, без .ipynb).

Примеры:
    python main.py                                    # синтетическое демо (classification + regression)
    python main.py --data data.csv --target price     # свой CSV, задача определится автоматически
    python main.py --data data.csv --target churn --task classification --trials 50 --smote
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import ml


def synthetic(task: str = "classification", n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Генерирует синтетический датафрейм с пропусками, категориальными и выбросом."""
    import numpy as np

    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.normal(35, 10, n),
        "income": rng.lognormal(10.5, 0.7, n),
        "score": rng.normal(0, 1, n),
        "city": rng.choice(["msk", "spb", "nsk", "ekb"], n),
        "sex": rng.choice(["m", "f"], n),
    })
    df.loc[rng.choice(n, 30, replace=False), "income"] = None  # пропуски
    df.loc[rng.choice(n, 20, replace=False), "city"] = None
    df.loc[:5, "income"] *= 8  # аномалии
    if task == "classification":
        df["target"] = ((df["score"] + rng.normal(0, 0.7, n) + (df["city"] == "msk") * 0.8) > 0.3).astype(int)
    else:
        df["target"] = 3.0 * df["score"] + 0.00002 * df["income"].fillna(1e6) + rng.normal(0, 1, n)
    return df


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Universal ML pipeline (CRISP-DM, .py only)")
    p.add_argument("--data", default=None, help="Путь к CSV/Excel/Parquet. Без него — синтетическое демо.")
    p.add_argument("--target", default="target", help="Имя целевой колонки")
    p.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    p.add_argument("--trials", type=int, default=15, help="Число trials Optuna (0 — выкл.)")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv", type=int, default=5, dest="cv_splits")
    p.add_argument("--smote", action="store_true", help="SMOTE для дисбаланса (classification)")
    p.add_argument("--drop-anomalies", action="store_true", help="Удалить выбросы из train")
    p.add_argument("--out", default="reports", help="Куда сохранять отчёты/модель")
    p.add_argument("--sep", default=None, help="Разделитель CSV (авто, если не задан)")
    return p.parse_args()


def load_data(path: str, sep: str | None) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".csv":
        return pd.read_csv(p, sep=sep or ",")
    if p.suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(f"Неизвестный формат: {p.suffix} (csv/xlsx/parquet)")


def main() -> None:
    a = parse()
    if a.data is None:
        for t in ("classification", "regression"):
            print(f"\n{'=' * 60}\nDEMO: {t}\n{'=' * 60}")
            ml.run(synthetic(t), target="target", task=t, trials=min(a.trials, 10),
                   test_size=a.test_size, cv_splits=3, out=f"{a.out}/{t}")
        print(f"\nГотово. Смотри {a.out}/classification и {a.out}/regression")
        return
    df = load_data(a.data, a.sep)
    ml.run(df, target=a.target, task=a.task, trials=a.trials, test_size=a.test_size,
           cv_splits=a.cv_splits, use_smote=a.smote, drop_anomalies=a.drop_anomalies, out=a.out)


if __name__ == "__main__":
    main()
