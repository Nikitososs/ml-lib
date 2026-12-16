# 06_models — Модели

Код методов ниже идёт последовательно, как ячейки для ноутбука.
Перед первым импортом этапов выполни `import paths` (добавляет папки `NN_*` в `sys.path`).

## `06_models/registry.py`

Реестры моделей `get_models_clf()` / `get_models_reg()` (маленькие билдеры).

```python
"""Модели: явные реестры _clf / _reg, разбитые на маленькие группы."""
```

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier,
                              BaggingRegressor, ExtraTreesClassifier, ExtraTreesRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor, StackingClassifier,
                              StackingRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF
from sklearn.linear_model import (ElasticNet, HuberRegressor, Lasso, LinearRegression,
                                  LogisticRegression, Ridge)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import paths
from common import HAS_CAT, HAS_INT, HAS_LGB, HAS_XGB, RND
```

```python
def _merge(*parts: dict) -> dict:
    out = {}
    for p in parts:
        out.update(p)
    return out
```

```python
def _clf_baselines() -> dict:
    return {"dummy_clf": DummyClassifier(strategy="stratified"),
            "logreg_clf": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "nb_clf": GaussianNB(),
            "lda_clf": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")}
```

```python
def _clf_knn_svc() -> dict:
    return {"knn_clf": KNeighborsClassifier(weights="distance"),
            "svc_clf": SVC(kernel="rbf", class_weight="balanced", random_state=RND)}
```

```python
def _clf_tree_mlp() -> dict:
    return {"tree_clf": DecisionTreeClassifier(class_weight="balanced", random_state=RND),
            "mlp_clf": MLPClassifier(hidden_layer_sizes=(48,), max_iter=2000, early_stopping=True, random_state=RND)}
```

```python
def _clf_bag_trees() -> dict:
    return {"bag_clf": BaggingClassifier(n_estimators=120, random_state=RND, n_jobs=-1),
            "rf_clf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RND, class_weight="balanced"),
            "et_clf": ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=RND, class_weight="balanced")}
```

```python
def _clf_boosting() -> dict:
    return {"ada_clf": AdaBoostClassifier(n_estimators=120, random_state=RND),
            "gb_clf": GradientBoostingClassifier(n_estimators=120, random_state=RND),
            "hgb_clf": HistGradientBoostingClassifier(max_iter=150, random_state=RND)}
```

```python
def _stack_clf():
    est = [("rf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RND)),
           ("hgb", HistGradientBoostingClassifier(max_iter=100, random_state=RND))]
    return StackingClassifier(estimators=est, final_estimator=LogisticRegression(max_iter=2000), cv=3, n_jobs=-1)
```

```python
def _ebm_clf() -> dict:
    if not HAS_INT:
        return {}
    from interpret.glassbox import ExplainableBoostingClassifier
    return {"ebm_clf": ExplainableBoostingClassifier(max_rounds=2000, outer_bags=8, random_state=RND, n_jobs=1)}
```

```python
def _xgb_clf() -> dict:
    if not HAS_XGB:
        return {}
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.9,
                      colsample_bytree=0.9, reg_lambda=1.0, eval_metric="logloss", n_jobs=-1, random_state=RND)
    return {"xgb_clf": m}
```

```python
def _lgbm_clf() -> dict:
    if not HAS_LGB:
        return {}
    from lightgbm import LGBMClassifier
    return {"lgbm_clf": LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=-1, random_state=RND)}
```

```python
def _cat_clf() -> dict:
    if not HAS_CAT:
        return {}
    from catboost import CatBoostClassifier
    return {"cat_clf": CatBoostClassifier(depth=6, learning_rate=0.05, iterations=400, verbose=False, random_state=RND)}
```

```python
def get_models_clf() -> dict:
    """Классификация: все семейства (суффикс _clf)."""
    return _merge(_clf_baselines(), _clf_knn_svc(), _clf_tree_mlp(), _clf_bag_trees(),
                  _clf_boosting(), {"stack_clf": _stack_clf()},
                  _ebm_clf(), _xgb_clf(), _lgbm_clf(), _cat_clf())
```

```python
def _reg_baselines() -> dict:
    return {"dummy_reg": DummyRegressor(strategy="mean"), "linear_reg": LinearRegression(),
            "ridge_reg": Ridge()}
```

```python
def _reg_regularized() -> dict:
    return {"lasso_reg": Lasso(max_iter=5000, random_state=RND),
            "elastic_reg": ElasticNet(max_iter=5000, random_state=RND),
            "huber_reg": HuberRegressor(max_iter=1000)}
```

```python
def _reg_local() -> dict:
    return {"knn_reg": KNeighborsRegressor(weights="distance"), "svr_reg": SVR(kernel="rbf"),
            "tree_reg": DecisionTreeRegressor(random_state=RND),
            "mlp_reg": MLPRegressor(hidden_layer_sizes=(48,), max_iter=2000, early_stopping=True, random_state=RND)}
```

```python
def _reg_bag_trees() -> dict:
    return {"bag_reg": BaggingRegressor(n_estimators=120, random_state=RND, n_jobs=-1),
            "rf_reg": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RND),
            "et_reg": ExtraTreesRegressor(n_estimators=200, n_jobs=-1, random_state=RND)}
```

```python
def _reg_boosting() -> dict:
    return {"ada_reg": AdaBoostRegressor(n_estimators=120, random_state=RND),
            "gb_reg": GradientBoostingRegressor(n_estimators=120, random_state=RND),
            "hgb_reg": HistGradientBoostingRegressor(max_iter=150, random_state=RND)}
```

```python
def _poly_ridge():
    return Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)), ("ridge", Ridge())])
```

```python
def _spline_pipe():
    return Pipeline([("splinetransformer", SplineTransformer(n_knots=5, degree=3)), ("ridge", Ridge())])
```

```python
def _gpr_model():
    return GaussianProcessRegressor(kernel=C(1.0) * RBF(1.0), random_state=RND)
```

```python
def _reg_transforms() -> dict:
    return {"poly_ridge_reg": _poly_ridge(), "spline_reg": _spline_pipe(),
            "gpr_reg": _gpr_model(), "plsr_reg": PLSRegression(n_components=2)}
```

```python
def _stack_reg():
    est = [("rf", RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=RND)),
           ("hgb", HistGradientBoostingRegressor(max_iter=100, random_state=RND))]
    return StackingRegressor(estimators=est, final_estimator=Ridge(), cv=3, n_jobs=-1)
```

```python
def _ebm_reg() -> dict:
    if not HAS_INT:
        return {}
    from interpret.glassbox import ExplainableBoostingRegressor
    return {"ebm_reg": ExplainableBoostingRegressor(max_rounds=2000, outer_bags=8, random_state=RND, n_jobs=1)}
```

```python
def _xgb_reg() -> dict:
    if not HAS_XGB:
        return {}
    from xgboost import XGBRegressor
    m = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.9,
                     colsample_bytree=0.9, reg_lambda=1.0, n_jobs=-1, random_state=RND)
    return {"xgb_reg": m}
```

```python
def _lgbm_reg() -> dict:
    if not HAS_LGB:
        return {}
    from lightgbm import LGBMRegressor
    return {"lgbm_reg": LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=-1, random_state=RND)}
```

```python
def _cat_reg() -> dict:
    if not HAS_CAT:
        return {}
    from catboost import CatBoostRegressor
    return {"cat_reg": CatBoostRegressor(depth=6, learning_rate=0.05, iterations=400, verbose=False, random_state=RND)}
```

```python
def get_models_reg() -> dict:
    """Регрессия: все семейства (суффикс _reg)."""
    return _merge(_reg_baselines(), _reg_regularized(), _reg_local(), _reg_bag_trees(),
                  _reg_boosting(), _reg_transforms(), {"stack_reg": _stack_reg()},
                  _ebm_reg(), _xgb_reg(), _lgbm_reg(), _cat_reg())
```

## `06_models/optuna_configs.py`

Декларативные пространства поиска Optuna для всех моделей, бюджеты и применение параметров.

```python
"""Optuna-конфиги ВСЕХ моделей — декларативно, мелкими блоками.

Формат: {"param": {"type": "float"/"int"/"categorical", "low":.., "high":.., "log":.. / "choices":[...]}}
"""
```

```python
LOGREG_CLF_SPACE = {"C": {"type": "float", "low": 1e-3, "high": 10, "log": True}}
```

```python
RF_CLF_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 500},
                "max_depth": {"type": "int", "low": 3, "high": 20},
                "min_samples_split": {"type": "int", "low": 2, "high": 10}}
```

```python
XGB_CLF_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 600},
                 "max_depth": {"type": "int", "low": 3, "high": 10},
                 "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
                 "subsample": {"type": "float", "low": 0.6, "high": 1.0},
                 "colsample_bytree": {"type": "float", "low": 0.6, "high": 1.0},
                 "reg_lambda": {"type": "float", "low": 1e-3, "high": 10, "log": True},
                 "min_child_weight": {"type": "float", "low": 1.0, "high": 50, "log": True}}
```

```python
LGBM_CLF_SPACE = {"n_estimators": {"type": "int", "low": 100, "high": 600},
                  "num_leaves": {"type": "int", "low": 15, "high": 255},
                  "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
                  "subsample": {"type": "float", "low": 0.6, "high": 1.0},
                  "min_child_samples": {"type": "int", "low": 5, "high": 70}}
```

```python
CAT_CLF_SPACE = {"iterations": {"type": "int", "low": 100, "high": 600},
                 "depth": {"type": "int", "low": 3, "high": 10},
                 "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
                 "l2_leaf_reg": {"type": "float", "low": 1e-2, "high": 10, "log": True},
                 "random_strength": {"type": "float", "low": 0.01, "high": 10, "log": True}}
```

```python
NB_CLF_SPACE = {"var_smoothing": {"type": "float", "low": 1e-9, "high": 1e-6, "log": True}}
```

```python
LDA_CLF_SPACE = {}
```

```python
KNN_CLF_SPACE = {"n_neighbors": {"type": "int", "low": 3, "high": 30},
                 "weights": {"type": "categorical", "choices": ["uniform", "distance"]}}
```

```python
SVC_CLF_SPACE = {"C": {"type": "float", "low": 0.05, "high": 100, "log": True},
                 "gamma": {"type": "float", "low": 1e-4, "high": 1.0, "log": True}}
```

```python
TREE_CLF_SPACE = {"criterion": {"type": "categorical", "choices": ["gini", "entropy"]},
                  "max_depth": {"type": "int", "low": 3, "high": 20},
                  "min_samples_leaf": {"type": "int", "low": 1, "high": 10}}
```

```python
BAG_CLF_SPACE = {"n_estimators": {"type": "int", "low": 50, "high": 200},
                 "max_samples": {"type": "float", "low": 0.5, "high": 1.0}}
```

```python
ET_CLF_SPACE = dict(RF_CLF_SPACE)
```

```python
ADA_CLF_SPACE = {"n_estimators": {"type": "int", "low": 50, "high": 200},
                 "learning_rate": {"type": "float", "low": 0.1, "high": 2.0}}
```

```python
GB_CLF_SPACE = {"n_estimators": {"type": "int", "low": 50, "high": 200},
                "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
                "max_depth": {"type": "int", "low": 2, "high": 5}}
```

```python
HGB_CLF_SPACE = {"learning_rate": {"type": "float", "low": 0.008, "high": 0.2, "log": True},
                 "max_iter": {"type": "int", "low": 100, "high": 400},
                 "max_leaf_nodes": {"type": "int", "low": 3, "high": 32},
                 "l2_regularization": {"type": "float", "low": 0.01, "high": 100, "log": True}}
```

```python
MLP_CLF_SPACE = {"hidden_layer_sizes": {"type": "categorical", "choices": [(32,), (64,), (32, 16)]},
                 "activation": {"type": "categorical", "choices": ["relu", "tanh"]},
                 "alpha": {"type": "float", "low": 1e-6, "high": 1e-1, "log": True}}
```

```python
STACK_CLF_SPACE = {"final_estimator__C": {"type": "float", "low": 1e-3, "high": 10, "log": True}}
```

```python
EBM_CLF_SPACE = {"learning_rate": {"type": "float", "low": 0.005, "high": 0.2, "log": True},
                 "max_leaves": {"type": "int", "low": 2, "high": 5},
                 "min_samples_leaf": {"type": "int", "low": 2, "high": 20},
                 "interactions": {"type": "categorical", "choices": [0, 5, 10]},
                 "outer_bags": {"type": "categorical", "choices": [2, 4, 8]},
                 "max_bins": {"type": "categorical", "choices": [256, 1024]}}
```

```python
RIDGE_REG_SPACE = {"alpha": {"type": "float", "low": 1e-3, "high": 100, "log": True}}
```

```python
LASSO_REG_SPACE = {"alpha": {"type": "float", "low": 1e-4, "high": 10, "log": True}}
```

```python
ELASTIC_REG_SPACE = {"alpha": {"type": "float", "low": 1e-4, "high": 10, "log": True},
                     "l1_ratio": {"type": "float", "low": 0.05, "high": 0.95}}
```

```python
HUBER_REG_SPACE = {"epsilon": {"type": "float", "low": 1.1, "high": 2.5},
                   "alpha": {"type": "float", "low": 1e-5, "high": 1.0, "log": True}}
```

```python
KNN_REG_SPACE = dict(KNN_CLF_SPACE)
```

```python
SVR_REG_SPACE = {"C": {"type": "float", "low": 0.05, "high": 1000, "log": True},
                 "gamma": {"type": "float", "low": 1e-4, "high": 1.0, "log": True},
                 "epsilon": {"type": "float", "low": 0.005, "high": 0.5, "log": True}}
```

```python
TREE_REG_SPACE = {"criterion": {"type": "categorical", "choices": ["squared_error", "absolute_error"]},
                  "max_depth": {"type": "int", "low": 3, "high": 20},
                  "min_samples_leaf": {"type": "int", "low": 1, "high": 10}}
```

```python
BAG_REG_SPACE = dict(BAG_CLF_SPACE)
```

```python
RF_REG_SPACE = dict(RF_CLF_SPACE)
```

```python
ET_REG_SPACE = dict(RF_CLF_SPACE)
```

```python
ADA_REG_SPACE = dict(ADA_CLF_SPACE)
```

```python
GB_REG_SPACE = dict(GB_CLF_SPACE)
```

```python
HGB_REG_SPACE = dict(HGB_CLF_SPACE)
```

```python
MLP_REG_SPACE = dict(MLP_CLF_SPACE)
```

```python
POLY_RIDGE_REG_SPACE = {"ridge__alpha": {"type": "float", "low": 1.0, "high": 1e5, "log": True},
                        "poly__degree": {"type": "categorical", "choices": [2, 3]}}
```

```python
SPLINE_REG_SPACE = {"splinetransformer__n_knots": {"type": "categorical", "choices": [3, 5, 8]},
                    "splinetransformer__degree": {"type": "categorical", "choices": [2, 3]},
                    "ridge__alpha": {"type": "float", "low": 1e-4, "high": 1e4, "log": True}}
```

```python
GPR_REG_SPACE = {"kernel__k2__length_scale": {"type": "float", "low": 1e-2, "high": 10, "log": True}}
```

```python
PLSR_REG_SPACE = {"n_components": {"type": "int", "low": 1, "high": 5}}
```

```python
STACK_REG_SPACE = {"final_estimator__alpha": {"type": "float", "low": 1e-3, "high": 1e3, "log": True}}
```

```python
XGB_REG_SPACE = dict(XGB_CLF_SPACE)
```

```python
LGBM_REG_SPACE = dict(LGBM_CLF_SPACE)
```

```python
CAT_REG_SPACE = dict(CAT_CLF_SPACE)
```

```python
EBM_REG_SPACE = dict(EBM_CLF_SPACE)
```

```python
_SPACES_CLF = {
    "logreg_clf": LOGREG_CLF_SPACE, "nb_clf": NB_CLF_SPACE, "lda_clf": LDA_CLF_SPACE,
    "knn_clf": KNN_CLF_SPACE, "svc_clf": SVC_CLF_SPACE, "tree_clf": TREE_CLF_SPACE,
    "bag_clf": BAG_CLF_SPACE, "rf_clf": RF_CLF_SPACE, "et_clf": ET_CLF_SPACE,
    "ada_clf": ADA_CLF_SPACE, "gb_clf": GB_CLF_SPACE, "hgb_clf": HGB_CLF_SPACE,
    "mlp_clf": MLP_CLF_SPACE, "stack_clf": STACK_CLF_SPACE, "ebm_clf": EBM_CLF_SPACE,
    "xgb_clf": XGB_CLF_SPACE, "lgbm_clf": LGBM_CLF_SPACE, "cat_clf": CAT_CLF_SPACE,
    "dummy_clf": {},
}
```

```python
_SPACES_REG = {
    "ridge_reg": RIDGE_REG_SPACE, "lasso_reg": LASSO_REG_SPACE, "elastic_reg": ELASTIC_REG_SPACE,
    "huber_reg": HUBER_REG_SPACE, "knn_reg": KNN_REG_SPACE, "svr_reg": SVR_REG_SPACE,
    "tree_reg": TREE_REG_SPACE, "bag_reg": BAG_REG_SPACE, "rf_reg": RF_REG_SPACE,
    "et_reg": ET_REG_SPACE, "ada_reg": ADA_REG_SPACE, "gb_reg": GB_REG_SPACE,
    "hgb_reg": HGB_REG_SPACE, "mlp_reg": MLP_REG_SPACE, "poly_ridge_reg": POLY_RIDGE_REG_SPACE,
    "spline_reg": SPLINE_REG_SPACE, "gpr_reg": GPR_REG_SPACE, "plsr_reg": PLSR_REG_SPACE,
    "stack_reg": STACK_REG_SPACE, "ebm_reg": EBM_REG_SPACE, "xgb_reg": XGB_REG_SPACE,
    "lgbm_reg": LGBM_REG_SPACE, "cat_reg": CAT_REG_SPACE, "dummy_reg": {}, "linear_reg": {},
}
```

```python
SPACES = {**_SPACES_CLF, **_SPACES_REG}
```

```python
BUDGETS = {"ebm_clf": 20, "ebm_reg": 20, "gpr_reg": 10,
           "stack_clf": 5, "stack_reg": 5, "svc_clf": 15}
```

```python
NO_TUNE = {"dummy_clf", "dummy_reg", "linear_reg", "lda_clf"}
```

```python
def budget(name: str, trials: int) -> int:
    return min(trials, BUDGETS.get(name, trials))
```

```python
def _suggest_param(trial, name: str, cfg: dict):
    t = cfg["type"]
    if t == "int":
        return trial.suggest_int(name, cfg["low"], cfg["high"])
    if t == "float":
        return trial.suggest_float(name, cfg["low"], cfg["high"], log=cfg.get("log", False))
    if t == "categorical":
        return trial.suggest_categorical(name, cfg["choices"])
    raise ValueError(f"Unknown param type: {t}")
```

```python
def suggest_from_space(trial, space: dict) -> dict:
    return {n: _suggest_param(trial, n, c) for n, c in space.items()}
```

```python
def suggest(trial, name: str) -> dict:
    if name not in SPACES:
        raise KeyError(f"Нет optuna-конфига для {name}. Доступны: {sorted(SPACES)}")
    return suggest_from_space(trial, SPACES[name])
```

```python
def apply_params(model, p: dict):
    for k, v in p.items():
        try:
            model.set_params(**{k: v})
        except Exception:
            pass
    return model
```
