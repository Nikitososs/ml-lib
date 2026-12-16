# Документация ml-lib

Многофайловая документация по этапам CRISP-DM. В каждом файле — код методов
из соответствующего модуля **без изменений**, последовательно, отдельными
ячейками-блоками: можно копировать сверху вниз в ноутбук.

## Порядок файлов

| Файл | Этап | Исходник |
|---|---|---|
| [00_core.md](00_core.md) | Ядро, утилиты, флаги библиотек | `00_core/common.py` |
| [00_data.md](00_data.md) | Загрузка данных и меток | `00_data/loader.py` |
| [01_eda.md](01_eda.md) | EDA и визуализации | `01_eda/eda_methods.py` |
| [02_missing.md](02_missing.md) | Пропуски | `02_missing/report.py` |
| [03_outliers.md](03_outliers.md) | Выбросы и матрица флагов | `03_outliers/detection.py` |
| [04_preprocessing.md](04_preprocessing.md) | Базовая предобработка `_clf` / `_reg` | `04_preprocessing/base.py` |
| [05_features.md](05_features.md) | Фича-инжиниринг (даты, MI, PCA) | `05_features/engineering.py` |
| [06_models.md](06_models.md) | Модели и Optuna-конфиги | `06_models/registry.py`, `06_models/optuna_configs.py` |
| [07_training.md](07_training.md) | CV, Optuna, рефит | `07_training/train.py` |
| [08_testing.md](08_testing.md) | Сплит и метрики | `08_testing/splitting.py`, `08_testing/metrics.py` |
| [09_interpretation.md](09_interpretation.md) | Confusion/ROC, SHAP, permutation, EBM вклады | `09_interpretation/interpretation.py` |
| [10_pipeline.md](10_pipeline.md) | Сборка полного пайплайна | `10_pipeline/pipeline.py` |
| [11_cli.md](11_cli.md) | Точки входа и CLI | `paths.py`, `main.py`, `ml.py` |

## Как собирать решение в ноутбуке

1. Один раз выполни `import paths` — папки `NN_*` добавятся в `sys.path`.
2. Копируй блоки из файлов в порядке номеров: EDA → пропуски → выбросы →
   предобработка → фичи → модели → обучение → тестирование → интерпретация.
3. Для готового прогона без сборки по ячейкам используй `10_pipeline.md`
   (`run_clf` / `run_reg`) или CLI (`11_cli.md`).

Особенности:
- каждая функция короткая (≤12 строк) и решает одну задачу;
- типы задач не определяются автоматически: используй явные суффиксы `_clf` / `_reg`;
- препроцессинг и импутация обучаются внутри пайплайна только на train-фолдах;
- используются только разрешённые библиотеки; опциональные обёрнуты в `try/except`.
