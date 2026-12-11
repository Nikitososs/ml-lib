# ml-lib — набор копипаст-методов для сборки решения в ноутбуке

Каждый модуль = мелкие независимые функции. На экзамене копируешь нужные ячейки
в ноутбук и собираешь решение. Год-методов нет: вместо `eda()` — отдельные
`plot_*` (сетки по **всем** признакам), вместо автоопределения задачи —
дублирование `_clf` / `_reg`.

## Модули и что копировать

| Файл | Функции (каждая — одна ячейка) |
|---|---|
| `eda.py` | `print_summary`, `plot_target`, `plot_distributions` (сетка hist по всем числовым), `plot_boxplots` (сетка боксов), `plot_corr_heatmap`, `plot_categorical_bars` (сетка по всем категориям), `plot_pairplot` |
| `missing.py` | `missing_report` (таблица), `plot_missing` (missingno матрица+bar) |
| `outliers.py` | `iqr_flags`, `mad_flags`, `isolation_flags` (pyod/sklearn, train-only), `flags_matrix` (матрица iqr/mad/isolation), `plot_anomalies` |
| `features.py` | `add_date_parts`, `build_preprocessor_clf` / `build_preprocessor_reg` |
| `models.py` | `get_models_clf()` (`dummy_clf/logreg_clf/rf_clf/ebm_clf/xgb_clf/lgbm_clf/cat_clf`), `get_models_reg()` (`dummy_reg/linear_reg/ridge_reg/rf_reg/ebm_reg/xgb_reg/lgbm_reg/cat_reg`) |
| `optuna_configs.py` | `suggest_*_clf/reg()` для **всех** моделей (вкл. `ebm` из `interpret`), `SPACES`, `suggest()`, `apply_params()` |
| `train.py` | `split_clf/reg`, `make_pipe_clf/reg`, `cv_compare`, `tune_optuna`, `save_optuna_plots` |
| `interpretation.py` | `plot_confusion_matrix`, `plot_roc_curve`, `plot_regression_diagnostics`, `permutation_plot`, `shap_plots`, `interpret_clf/reg` |
| `pipeline.py` | Готовая цепочка: `run_clf` / `run_reg` / `run` |

## Сборка в ноутбуке (копипаст)

```python
# 1. EDA — по одной ячейке на график
from eda import print_summary, plot_target, plot_distributions, plot_boxplots, plot_corr_heatmap, plot_categorical_bars, plot_pairplot
from missing import missing_report, plot_missing
print_summary(df, "target", "clf"); missing_report(df); plot_missing(df)
plot_target(df, "target", "clf"); plot_distributions(X); plot_boxplots(X)
plot_corr_heatmap(df, "target"); plot_categorical_bars(X); plot_pairplot(df, "target", "clf")

# 2. Выбросы (только train!) + матрица флагов
from outliers import isolation_flags, flags_matrix, plot_anomalies
flags = isolation_flags(Xtr_num); plot_anomalies(Xtr_num, flags)
m = flags_matrix(Xtr_num)  # iqr/mad/isolation/outlier_any

# 3. Модели + Optuna-конфиги (все модели покрыты)
from models import get_models_clf; from optuna_configs import suggest, SPACES
models = get_models_clf()  # + ebm_clf из interpret

# 4. Обучение целиком
from pipeline import run_clf, run_reg
run_clf(df, target="churn", trials=30, use_smote=True, out="reports/clf")
```

## CLI

```bash
pip install -r requirements.txt
python main.py --data data.csv --target churn --task clf --trials 50 --smote
python main.py --data data.csv --target price --task reg --trials 30
```

Только разрешённые библиотеки; опциональные (`xgb/lgbm/cat/shap/pyod/interpret`) — в `try/except`.
