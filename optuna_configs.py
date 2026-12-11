"""Optuna-конфиги для ВСЕХ доступных моделей (как mls4 ModelConfig, но компактно).

Имена с префиксами _clf / _reg, дублирование осознанное.
Каждая suggest_* — пространство поиска; dispatcher suggest(trial, name).
"""
# --- classification ---
def suggest_dummy_clf(trial): return {}
def suggest_logreg_clf(trial):
    return {"C": trial.suggest_float("C", 1e-3, 10, log=True)}

def suggest_rf_clf(trial):
    return {"n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10)}

def suggest_xgb_clf(trial):
    return {"n_estimators": trial.suggest_int("n_est", 100, 600),
            "max_depth": trial.suggest_int("depth", 3, 10),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}

def suggest_lgbm_clf(trial):
    return {"n_estimators": trial.suggest_int("n_est", 100, 600),
            "num_leaves": trial.suggest_int("leaves", 15, 255),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0)}

def suggest_cat_clf(trial):
    return {"iterations": trial.suggest_int("n_est", 100, 600),
            "depth": trial.suggest_int("depth", 3, 10),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_float("l2", 1e-2, 10, log=True)}

# --- interpretable (interpret / EBM) ---
def suggest_ebm_clf(trial):
    return {"learning_rate": trial.suggest_float("lr", 0.005, 0.2, log=True),
            "max_leaves": trial.suggest_int("max_leaves", 2, 5),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 20),
            "interactions": trial.suggest_categorical("interactions", [0, 5, 10])}

def suggest_ebm_reg(trial): return suggest_ebm_clf(trial)

# --- regression ---
def suggest_dummy_reg(trial): return {}
def suggest_linear_reg(trial): return {}
def suggest_ridge_reg(trial):
    return {"alpha": trial.suggest_float("alpha", 1e-3, 100, log=True)}

def suggest_rf_reg(trial):
    return {"n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10)}

def suggest_xgb_reg(trial): return suggest_xgb_clf(trial)
def suggest_lgbm_reg(trial): return suggest_lgbm_clf(trial)
def suggest_cat_reg(trial): return suggest_cat_clf(trial)


SPACES = {"dummy_clf": suggest_dummy_clf, "logreg_clf": suggest_logreg_clf,
          "rf_clf": suggest_rf_clf, "xgb_clf": suggest_xgb_clf,
          "lgbm_clf": suggest_lgbm_clf, "cat_clf": suggest_cat_clf,
          "ebm_clf": suggest_ebm_clf, "ebm_reg": suggest_ebm_reg,
          "dummy_reg": suggest_dummy_reg, "linear_reg": suggest_linear_reg,
          "ridge_reg": suggest_ridge_reg, "rf_reg": suggest_rf_reg,
          "xgb_reg": suggest_xgb_reg, "lgbm_reg": suggest_lgbm_reg, "cat_reg": suggest_cat_reg}

NO_TUNE = {"dummy_clf", "dummy_reg", "linear_reg"}


def suggest(trial, name: str) -> dict:
    """Диспетчер конфигов по имени модели _clf/_reg."""
    fn = SPACES.get(name)
    if fn is None:
        raise KeyError(f"Нет optuna-конфига для {name}. Доступны: {sorted(SPACES)}")
    return fn(trial)


def apply_params(model, name: str, p: dict):
    """Применить optuna-параметры. Алиасы n_est/depth под xgb/lgbm/cat."""
    alias = {"n_est": "iterations" if name.startswith("cat_") else "n_estimators",
             "depth": "depth" if name.startswith("cat_") else "max_depth"}
    for k, v in p.items():
        try:
            model.set_params(**{alias.get(k, k): v})
        except Exception:
            pass
    return model
