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
                 "reg_lambda": {"type": "float", "low": 1e-3, "high": 10, "log": True},
                 "min_child_weight": {"type": "float", "low": 1.0, "high": 50, "log": True}}  # kanss

LGBM_CLF_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 600},
                  "num_leaves": {"type": "int", "low": 15, "high": 255},
                  "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
                  "subsample": {"type": "float", "low": 0.6, "high": 1.0},
                  "min_child_samples": {"type": "int", "low": 5, "high": 70}}  # kanss

CAT_CLF_SPACE = {"iterations": {"type": "int", "low": 100, "high": 600},
                 "depth": {"type": "int", "low": 3, "high": 10},
                 "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
                 "l2_leaf_reg": {"type": "float", "low": 1e-2, "high": 10, "log": True},
                 "random_strength": {"type": "float", "low": 0.01, "high": 10, "log": True}}  # kanss

# --- classification: семейства DOTA ---
NB_CLF_SPACE = {"var_smoothing": {"type": "float", "low": 1e-9, "high": 1e-6, "log": True}}  # DOTA [1e-9, 1e-7]
LDA_CLF_SPACE = {}  # solver lsqr + shrinkage auto, тюнить нечего

KNN_CLF_SPACE = {"n_neighbors": {"type": "int", "low": 3, "high": 30},  # DOTA {3,5,9}; kanss 3..100
                 "weights": {"type": "categorical", "choices": ["uniform", "distance"]}}

SVC_CLF_SPACE = {"C": {"type": "float", "low": 0.05, "high": 100, "log": True},  # DOTA {0.5,1,3}
                 "gamma": {"type": "float", "low": 1e-4, "high": 1.0, "log": True}}  # kanss SVR

TREE_CLF_SPACE = {"criterion": {"type": "categorical", "choices": ["gini", "entropy"]},
                  "max_depth": {"type": "int", "low": 3, "high": 20},  # DOTA {3,5,None}
                  "min_samples_leaf": {"type": "int", "low": 1, "high": 10}}  # DOTA {1,3}

BAG_CLF_SPACE = {"n_estimators": {"type": "int", "low": 50, "high": 200},
                 "max_samples": {"type": "float", "low": 0.5, "high": 1.0}}  # DOTA {0.7,1.0}

ET_CLF_SPACE = dict(RF_CLF_SPACE)

ADA_CLF_SPACE = {"n_estimators": {"type": "int", "low": 50, "high": 200},
                 "learning_rate": {"type": "float", "low": 0.1, "high": 2.0}}  # DOTA {0.3,0.8}

GB_CLF_SPACE = {"n_estimators": {"type": "int", "low": 50, "high": 200},
                "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},  # DOTA {0.03,0.1}
                "max_depth": {"type": "int", "low": 2, "high": 5}}  # DOTA {2,3}

HGB_CLF_SPACE = {"learning_rate": {"type": "float", "low": 0.008, "high": 0.2, "log": True},  # kanss+DOTA
                 "max_iter": {"type": "int", "low": 100, "high": 400},
                 "max_leaf_nodes": {"type": "int", "low": 3, "high": 32},  # DOTA {7,15}
                 "l2_regularization": {"type": "float", "low": 0.01, "high": 100, "log": True}}

MLP_CLF_SPACE = {"hidden_layer_sizes": {"type": "categorical", "choices": [(32,), (64,), (32, 16)]},  # kanss+DOTA
                 "activation": {"type": "categorical", "choices": ["relu", "tanh"]},
                 "alpha": {"type": "float", "low": 1e-6, "high": 1e-1, "log": True}}

STACK_CLF_SPACE = {"final_estimator__C": {"type": "float", "low": 1e-3, "high": 10, "log": True}}  # mls4 stacking
EBM_CLF_SPACE = {"learning_rate": {"type": "float", "low": 0.005, "high": 0.2, "log": True},
                 "max_leaves": {"type": "int", "low": 2, "high": 5},
                 "min_samples_leaf": {"type": "int", "low": 2, "high": 20},
                 "interactions": {"type": "categorical", "choices": [0, 5, 10]},
                 "outer_bags": {"type": "categorical", "choices": [2, 4, 8]},
                 "max_bins": {"type": "categorical", "choices": [256, 1024]}}

# --- regression: семейства mls4/kanss ---
RIDGE_REG_SPACE = {"alpha": {"type": "float", "low": 1e-3, "high": 100, "log": True}}

LASSO_REG_SPACE = {"alpha": {"type": "float", "low": 1e-4, "high": 10, "log": True}}  # mls4+kanss

ELASTIC_REG_SPACE = {"alpha": {"type": "float", "low": 1e-4, "high": 10, "log": True},
                     "l1_ratio": {"type": "float", "low": 0.05, "high": 0.95}}  # mls4+kanss

HUBER_REG_SPACE = {"epsilon": {"type": "float", "low": 1.1, "high": 2.5},  # kanss uniform(1.1, 1.4)->1.1..2.5
                   "alpha": {"type": "float", "low": 1e-5, "high": 1.0, "log": True}}

KNN_REG_SPACE = dict(KNN_CLF_SPACE)

SVR_REG_SPACE = {"C": {"type": "float", "low": 0.05, "high": 1000, "log": True},  # kanss
                 "gamma": {"type": "float", "low": 1e-4, "high": 1.0, "log": True},
                 "epsilon": {"type": "float", "low": 0.005, "high": 0.5, "log": True}}

TREE_REG_SPACE = {"criterion": {"type": "categorical", "choices": ["squared_error", "absolute_error"]},  # kanss
                  "max_depth": {"type": "int", "low": 3, "high": 20},
                  "min_samples_leaf": {"type": "int", "low": 1, "high": 10}}

BAG_REG_SPACE = dict(BAG_CLF_SPACE)
ET_REG_SPACE = dict(RF_CLF_SPACE)
ADA_REG_SPACE = dict(ADA_CLF_SPACE)
GB_REG_SPACE = dict(GB_CLF_SPACE)
HGB_REG_SPACE = dict(HGB_CLF_SPACE)
MLP_REG_SPACE = dict(MLP_CLF_SPACE)

POLY_RIDGE_REG_SPACE = {"ridge__alpha": {"type": "float", "low": 1.0, "high": 1e5, "log": True},  # kanss
                        "poly__degree": {"type": "categorical", "choices": [2, 3]}}

SPLINE_REG_SPACE = {"splinetransformer__n_knots": {"type": "categorical", "choices": [3, 5, 8]},  # kanss
                    "splinetransformer__degree": {"type": "categorical", "choices": [2, 3]},
                    "ridge__alpha": {"type": "float", "low": 1e-4, "high": 1e4, "log": True}}

GPR_REG_SPACE = {"kernel__k2__length_scale": {"type": "float", "low": 1e-2, "high": 10, "log": True}}  # kanss

PLSR_REG_SPACE = {"n_components": {"type": "int", "low": 1, "high": 5}}  # kanss plsr

STACK_REG_SPACE = {"final_estimator__alpha": {"type": "float", "low": 1e-3, "high": 1e3, "log": True}}  # mls4

RF_REG_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 500},
                "max_depth": {"type": "int", "low": 3, "high": 20},
                "min_samples_split": {"type": "int", "low": 2, "high": 10}}

XGB_REG_SPACE = dict(XGB_CLF_SPACE)
LGBM_REG_SPACE = dict(LGBM_CLF_SPACE)
CAT_REG_SPACE = dict(CAT_CLF_SPACE)
EBM_REG_SPACE = dict(EBM_CLF_SPACE)
RF_REG_SPACE = dict(RF_CLF_SPACE)

SPACES = {"logreg_clf": LOGREG_CLF_SPACE, "nb_clf": NB_CLF_SPACE, "lda_clf": LDA_CLF_SPACE,
          "knn_clf": KNN_CLF_SPACE, "svc_clf": SVC_CLF_SPACE, "tree_clf": TREE_CLF_SPACE,
          "bag_clf": BAG_CLF_SPACE, "rf_clf": RF_CLF_SPACE, "et_clf": ET_CLF_SPACE,
          "ada_clf": ADA_CLF_SPACE, "gb_clf": GB_CLF_SPACE, "hgb_clf": HGB_CLF_SPACE,
          "mlp_clf": MLP_CLF_SPACE, "stack_clf": STACK_CLF_SPACE,
          "xgb_clf": XGB_CLF_SPACE, "lgbm_clf": LGBM_CLF_SPACE,
          "cat_clf": CAT_CLF_SPACE, "ebm_clf": EBM_CLF_SPACE,
          "ridge_reg": RIDGE_REG_SPACE, "lasso_reg": LASSO_REG_SPACE, "elastic_reg": ELASTIC_REG_SPACE,
          "huber_reg": HUBER_REG_SPACE, "knn_reg": KNN_REG_SPACE, "svr_reg": SVR_REG_SPACE,
          "tree_reg": TREE_REG_SPACE, "bag_reg": BAG_REG_SPACE,
          "rf_reg": RF_REG_SPACE, "et_reg": ET_REG_SPACE,
          "ada_reg": ADA_REG_SPACE, "gb_reg": GB_REG_SPACE, "hgb_reg": HGB_REG_SPACE,
          "mlp_reg": MLP_REG_SPACE, "poly_ridge_reg": POLY_RIDGE_REG_SPACE,
          "spline_reg": SPLINE_REG_SPACE, "gpr_reg": GPR_REG_SPACE, "plsr_reg": PLSR_REG_SPACE,
          "stack_reg": STACK_REG_SPACE,
          "xgb_reg": XGB_REG_SPACE, "lgbm_reg": LGBM_REG_SPACE, "cat_reg": CAT_REG_SPACE,
          "ebm_reg": EBM_REG_SPACE,
          "dummy_clf": {}, "dummy_reg": {}, "linear_reg": {}}

# Бюджет поиска на модель (kanss-style search_budget): медленные режутся.
BUDGETS = {"ebm_clf": 20, "ebm_reg": 20, "gpr_reg": 10,
           "stack_clf": 5, "stack_reg": 5, "svc_clf": 15}
NO_TUNE = {"dummy_clf", "dummy_reg", "linear_reg", "lda_clf"}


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
