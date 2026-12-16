# ml-lib — набор копипаст-методов для сборки решения в ноутбуке

Каждый модуль = мелкие независимые функции. На экзамене копируешь нужные ячейки
в ноутбук и собираешь решение. Год-методов нет: вместо `eda()` — отдельные
`plot_*` (сетки по **всем** признакам), вместо автоопределения задачи —
дублирование `_clf` / `_reg`.

## Модули и что копировать

| Файл | Функции (каждая — одна ячейка) |
|---|---|
| `eda_methods.py` | `print_summary`, `num_cols/cat_cols`, `plot_target`, `plot_distributions` (сетка hist), `plot_boxplots` (сетка боксов), `plot_corr_heatmap`, `plot_categorical_bars` (сетка категорий), `plot_pairplot`, `mi_scores/plot_mi_scores`, `pca_embedding/plot_pca2d` |
| `missing.py` | `missing_report` (таблица), `plot_missing` (missingno матрица+bar) |
| `outliers.py` | `iqr_flags`, `mad_flags`, `isolation_flags`, `flags_matrix` (матрица iqr/mad/isolation), `plot_anomalies`, `flag_outliers` (шаг train-only), `drop_outliers` |
| `features.py` | `add_date_parts`, `build_preprocessor_clf` / `build_preprocessor_reg` |
| `models.py` | `get_models_clf()`: dummy/logreg/nb/lda/knn/svc/tree/bag/rf/et/ada/gb/hgb/mlp/stack/ebm(+xgb/lgbm/cat); `get_models_reg()`: dummy/linear/ridge/lasso/elastic/huber/knn/svr/tree/bag/rf/et/ada/gb/hgb/mlp/poly_ridge/spline/gpr/plsr/stack/ebm(+xgb/lgbm/cat) |
| `optuna_configs.py` | Декларативные `*_SPACE` конфиги всех моделей + `BUDGETS`, `_suggest_param`, `suggest_from_space`, `suggest`, `apply_params` |
| `train.py` | `split_clf/reg`, `make_pipe_clf/reg`, `cv_compare_clf/reg`, `_objective_clf/reg`, `tune_optuna_clf/reg`, `refit_best_clf/reg`, `final_pipe_clf/reg`, `save_optuna_plots` |
| `interpretation.py` | `plot_confusion_matrix`, `plot_roc_curve`, `plot_regression_diagnostics`, `permutation_scores/plot`, `shap_values/plot_shap_beeswarm/bar`, `ebm_global_scores/ebm_local_scores/ebm_global_plot/ebm_local_plot`, `interpret_clf/reg` |
| `metrics.py` | `metrics_clf` (accuracy/f1/precision/recall/roc_auc), `metrics_reg` (rmse/mae/r2) |
| `pipeline.py` | `eda_clf/eda_reg`, `prepare_clf/reg`, `select_clf/reg`, `tune_clf/reg`, `run_clf` / `run_reg` / `run` |

## Сборка в ноутбуке (копипаст)

```python
# 1. EDA — по одной ячейке на график
from eda_methods import (print_summary, plot_target, plot_distributions, plot_boxplots,
                         plot_corr_heatmap, plot_categorical_bars, plot_pairplot,
                         plot_mi_scores, plot_pca2d)
from missing import missing_report, plot_missing
print_summary(df, "target", "clf"); missing_report(df); plot_missing(df)
plot_target(df, "target", "clf"); plot_distributions(X); plot_boxplots(X)
plot_corr_heatmap(df, "target"); plot_categorical_bars(X); plot_pairplot(df, "target", "clf")
plot_mi_scores(X, df["target"], "clf"); plot_pca2d(X, df["target"], "clf")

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
# свои разделитель и отдельный файл меток:
python main.py --data data.csv --target activity --labels labels.csv --sep '$' --task clf
```

Только разрешённые библиотеки; опциональные (`xgb/lgbm/cat/shap/pyod/interpret`) — в `try/except`.
