# ml-lib — минимальный универсальный ML-пайплайн (plain .py, без .ipynb)

Полный цикл CRISP-DM в **2 файлах**: `ml.py` (библиотека) + `main.py` (точка входа).
Работает и для **regression**, и для **classification**. Стиль — как в `DOTA` / `mls4`:
препроцессинг внутри Pipeline на каждый фолд (без утечек), стратификация, Dummy-бейслайны,
train-only импутация/масштаб, воспроизводимость через `random_state=42`.

## CRISP-DM → код

| Этап | Что делается | Где в коде |
|---|---|---|
| Business/Data Understanding | `shape/dtypes/describe`, баланс таргета, дубликаты | `ml.eda()` → `01–06_*.png` |
| Пропуски | `missingno.matrix/bar` + медиана/мода **внутри** Pipeline | `ml.eda()` + `build_preprocessor()` |
| Аномалии | IQR-боксы + IsolationForest / `pyod.IForest` **только на train** | `ml.detect_anomalies()` → `07_anomalies.png` |
| Признаки | `ColumnTransformer`: числовые → median+StandardScaler, категории → most_frequent+OneHot; hook для datetime | `ml.build_preprocessor()` |
| CV + holdout | `train_test_split` (stratify для классификации) + `StratifiedKFold/KFold`; проверка непересечения | `ml.run()` |
| Бейслайны | Dummy + Linear/LogReg | `ml.get_models()` |
| Модели | RF + XGBoost + LightGBM + CatBoost (если установлены, иначе пропуск) | `ml.get_models()` |
| Оптимизация | Optuna, 3-fold внутри, `f1_weighted` / `-RMSE`; history + importances | `ml.suggest/apply_params` → `08–09_*.png` |
| Интерпретация | Permutation importance + SHAP beeswarm/bar; confusion/ROC или pred-vs-true/residuals | `ml.run()` → `10–14_*.png` |
| Deployment | `joblib.dump(model.joblib)` + `cv_results.csv` | `reports/` |

## Запуск

```bash
pip install -r requirements.txt

# Демо без данных (синтетика: классификация + регрессия)
python main.py

# Свой датасет (CSV/XLSX/Parquet)
python main.py --data data.csv --target price
python main.py --data data.csv --target churn --task classification --trials 50 --smote
python main.py --data data.csv --target y --drop-anomalies --out reports/exp1
```

Выход: `reports/<exp>/*.png` (EDA, аномалии, optuna, метрики, SHAP) + `model.joblib` + `cv_results.csv`.

## Файлы

- `ml.py` — весь пайплайн (~350 строк): EDA, пропуски, аномалии, признаки, CV, бейслайны, Optuna, интерпретация.
- `main.py` — CLI + синтетическое демо с пропусками/категориями/выбросами.
- `requirements.txt` — **только** разрешённые библиотеки с экзамена.
- `.gitignore`, `README.md`.

## Разрешённые библиотеки (Google Sheet)

`scikit-learn, xgboost, catboost, lightgbm, matplotlib, seaborn, pandas, numpy,
missingno, joblib, statsmodels, scipy, pyod, category_encoders, optuna,
imbalanced-learn, shap, openpyxl, plotly, tensorflow, torch, pyarrow,
streamlit, dash, streamlit_option_menu, interpret`.
Других зависимостей нет — всё опциональное обёрнуто в `try/except`, пайплайн
запускается даже на голом `sklearn+pandas`.
