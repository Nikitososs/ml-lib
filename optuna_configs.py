"""Optuna-конфиги ВСЕХ моделей — отдельным файлом, декларативно (как mls4 ModelConfig).

Формат пространства (mls4-style):
    {"param": {"type": "float"/"int"/"categorical", "low":.., "high":.., "log":.. / "choices":[...]}}
Для каждой модели: SPACE (пространство) + BUDGET (бюджет trials, как kanss search_budget).
Движок suggest_from_space() один на всех; suggest(trial, name) — диспетчер.
"""
# --- classification ---
LOGREG_CLF_SPACE = {"C": {"type": "float", "low": 1e-3, "high": 10, "log": True}}

RF_CLF_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 500},
                "max_depth": {"type": "int", "low": 3, "high": 20},
                "min_samples_split": {"type": "int", "low": 2, "high": 10}}

XGB_CLF_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 600},
                 "max_depth": {"type": "int", "low": 3, "high": 10},
                 "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
                 "subsample": {"type": "float", "low": 0.6, "high": 1.0},
                 "colsample_bytree": {"type": "float", "low": 0.6, "high": 1.0},
                 "reg_lambda": {"type": "float", "low": 1e-3, "high": 10, "log": True}}

LGBM_CLF_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 600},
                  "num_leaves": {"type": "int", "low": 15, "high": 255},
                  "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
                  "subsample": {"type": "float", "low": 0.6, "high": 1.0}}

CAT_CLF_SPACE = {"iterations": {"type": "int", "low": 100, "high": 600},
                 "depth": {"type": "int", "low": 3, "high": 10},
                 "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
                 "l2_leaf_reg": {"type": "float", "low": 1e-2, "high": 10, "log": True}}

# EBM (interpret): измерения как в kanss C0–C6 + lr/leaves
EBM_CLF_SPACE = {"learning_rate": {"type": "float", "low": 0.005, "high": 0.2, "log": True},
                 "max_leaves": {"type": "int", "low": 2, "high": 5},
                 "min_samples_leaf": {"type": "int", "low": 2, "high": 20},
                 "interactions": {"type": "categorical", "choices": [0, 5, 10]},
                 "outer_bags": {"type": "categorical", "choices": [2, 4, 8]},
                 "max_bins": {"type": "categorical", "choices": [256, 1024]}}

# --- regression ---
RIDGE_REG_SPACE = {"alpha": {"type": "float", "low": 1e-3, "high": 100, "log": True}}

RF_REG_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 500},
                "max_depth": {"type": "int", "low": 3, "high": 20},
                "min_samples_split": {"type": "int", "low": 2, "high": 10}}

XGB_REG_SPACE = dict(XGB_CLF_SPACE)
LGBM_REG_SPACE = dict(LGBM_CLF_SPACE)
CAT_REG_SPACE = dict(CAT_CLF_SPACE)
EBM_REG_SPACE = dict(EBM_CLF_SPACE)

SPACES = {"logreg_clf": LOGREG_CLF_SPACE, "rf_clf": RF_CLF_SPACE,
          "xgb_clf": XGB_CLF_SPACE, "lgbm_clf": LGBM_CLF_SPACE,
          "cat_clf": CAT_CLF_SPACE, "ebm_clf": EBM_CLF_SPACE,
          "ridge_reg": RIDGE_REG_SPACE, "rf_reg": RF_REG_SPACE,
          "xgb_reg": XGB_REG_SPACE, "lgbm_reg": LGBM_REG_SPACE,
          "cat_reg": CAT_REG_SPACE, "ebm_reg": EBM_REG_SPACE,
          "dummy_clf": {}, "dummy_reg": {}, "linear_reg": {}}

# Бюджет поиска на модель (kanss-style search_budget): EBM медленный — trials режутся.
BUDGETS = {"ebm_clf": 20, "ebm_reg": 20}
NO_TUNE = {"dummy_clf", "dummy_reg", "linear_reg"}


def budget(name: str, trials: int) -> int:
    """Эффективное число trials с учётом бюджета модели."""
    return min(trials, BUDGETS.get(name, trials))


def suggest_from_space(trial, space: dict) -> dict:
    """Один движок под все конфиги (mls4 create_optuna_study-style)."""
    p = {}
    for name, cfg in space.items():
        t = cfg["type"]
        if t == "int":
            p[name] = trial.suggest_int(name, cfg["low"], cfg["high"])
        elif t == "float":
            p[name] = trial.suggest_float(name, cfg["low"], cfg["high"], log=cfg.get("log", False))
        elif t == "categorical":
            p[name] = trial.suggest_categorical(name, cfg["choices"])
        else:
            raise ValueError(f"Unknown param type: {t}")
    return p


def suggest(trial, name: str) -> dict:
    """Диспетчер конфигов по имени модели _clf/_reg."""
    if name not in SPACES:
        raise KeyError(f"Нет optuna-конфига для {name}. Доступны: {sorted(SPACES)}")
    return suggest_from_space(trial, SPACES[name])


def apply_params(model, name: str, p: dict):
    """Применить optuna-параметры. Алиасы старого короткого формата — для совместимости."""
    alias = {"n_est": "iterations" if name.startswith("cat_") else "n_estimators",
             "depth": "depth" if name.startswith("cat_") else "max_depth",
             "lr": "learning_rate", "l2": "l2_leaf_reg",
             "colsample": "colsample_bytree", "leaves": "num_leaves"}
    for k, v in p.items():
        try:
            model.set_params(**{alias.get(k, k): v})
        except Exception:
            pass
    return model
