# ml-lib — набор маленьких методов-ячеек для сборки ML-решения в ноутбуке

Каждая функция — короткая (≤12 строк) независимая ячейка. Копируешь нужные
функции в ноутбук и собираешь пайплайн. Без автоопределения задачи — явные
постфиксы `_clf` / `_reg`. Полный цикл CRISP-DM: EDA → пропуски → выбросы →
предобработка → фичи → модели → обучение/тестирование → интерпретация.

## Структура

```
ml-lib/
├── main.py                         # CLI: --data --target --labels --sep --task
├── ml.py                           # фасад: from pipeline.pipeline import run_*
├── core/common.py                  # RND, save, флаги опциональных либ
├── data/io.py                      # load_data (csv/xlsx/parquet, sep), attach_labels
├── eda/eda_methods.py              # print_summary, plot_target/distributions/boxplots/
│                                   # corr_heatmap/categorical_bars/pairplot/mi/pca
├── missing/report.py               # missing_report, plot_missing (missingno)
├── outliers/detection.py           # iqr/mad/isolation flags, flags_matrix,
│                                   # plot_anomalies, flag_outliers, drop_outliers
├── preprocessing/base.py           # build_preprocessor_clf / build_preprocessor_reg
├── features/engineering.py         # add_date_parts, mi_scores, pca_embedding
├── models/registry.py              # get_models_clf / get_models_reg (16 clf + 22 reg)
├── models/optuna_configs.py        # *_SPACE конфиги, BUDGETS, suggest_from_space/suggest/apply_params
├── training/train.py               # make_pipe, cv_compare_clf/reg, tune_optuna_clf/reg,
│                                   # refit_best_clf/reg, final_pipe_clf/reg, save_optuna_plots
├── testing/splitting.py            # split_clf / split_reg
├── testing/metrics.py              # metrics_clf / metrics_reg
├── interpretation/interpretation.py# confusion/ROC/regression, permutation, SHAP,
│                                   # EBM global/local вклады, interpret_clf/reg
└── pipeline/pipeline.py            # eda_clf/reg, prepare_*, select_*, tune_*, run_clf/run_reg/run
```

## Сборка в ноутбуке (копипаст)

```python
from eda.eda_methods import (print_summary, plot_target, plot_distributions, plot_boxplots,
                             plot_corr_heatmap, plot_categorical_bars, plot_pairplot,
                             plot_mi_scores, plot_pca2d)
from missing.report import missing_report, plot_missing
from outliers.detection import flag_outliers, drop_outliers, flags_matrix
from preprocessing.base import build_preprocessor_clf
from features.engineering import add_date_parts
from models.registry import get_models_clf
from models.optuna_configs import suggest, SPACES
from testing.splitting import split_clf
from training.train import make_pipe_clf, cv_compare_clf, tune_optuna_clf
from interpretation.interpretation import interpret_clf

print_summary(df, "target", "clf"); missing_report(df); plot_missing(df)
plot_target(df, "target", "clf"); plot_distributions(X); plot_boxplots(X)
plot_corr_heatmap(df, "target"); plot_categorical_bars(X); plot_pairplot(df, "target", "clf")
plot_mi_scores(X, df["target"], "clf"); plot_pca2d(X, df["target"], "clf")

flags = flag_outliers(Xtr_num, out)             # train-only + матрица флагов
pre, num, cat = build_preprocessor_clf(X)
Xtr, Xte, ytr, yte = split_clf(X, y, test_size=0.2)
```

## CLI

```bash
pip install -r requirements.txt
python main.py --data data.csv --target churn --task clf --trials 50 --smote
python main.py --data data.csv --target price --task reg --trials 30
# свой разделитель и отдельный файл меток:
python main.py --data data.csv --target activity --labels labels.csv --sep '$' --task clf
```

Выход: `01_missing.png, 02_target.png, 03_dist.png, 04_box.png, 05_corr.png,
06_cat.png, 07_anomalies.png, 07_flags_matrix.csv, 08–09 optuna, 10_pair,
10_confusion/regression, 11_roc, 12_permutation, 13–14 SHAP, 15_mi, 16_pca,
17–18 EBM global/local, cv_results.csv, model.joblib`.

Только разрешённые библиотеки; опциональные (`xgb/lgbm/cat/shap/pyod/interpret`)
обёрнуты в `try/except`.
