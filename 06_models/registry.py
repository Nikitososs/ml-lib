"""Модели: явные реестры _clf / _reg, разбитые на маленькие группы."""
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


def _merge(*parts: dict) -> dict:
    out = {}
    for p in parts:
        out.update(p)
    return out


# --- classification builders ---
def _clf_baselines() -> dict:
    return {"dummy_clf": DummyClassifier(strategy="stratified"),
            "logreg_clf": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "nb_clf": GaussianNB(),
            "lda_clf": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")}


def _clf_knn_svc() -> dict:
    return {"knn_clf": KNeighborsClassifier(weights="distance"),
            "svc_clf": SVC(kernel="rbf", class_weight="balanced", random_state=RND)}


def _clf_tree_mlp() -> dict:
    return {"tree_clf": DecisionTreeClassifier(class_weight="balanced", random_state=RND),
            "mlp_clf": MLPClassifier(hidden_layer_sizes=(48,), max_iter=2000, early_stopping=True, random_state=RND)}


def _clf_bag_trees() -> dict:
    return {"bag_clf": BaggingClassifier(n_estimators=120, random_state=RND, n_jobs=-1),
            "rf_clf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RND, class_weight="balanced"),
            "et_clf": ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=RND, class_weight="balanced")}


def _clf_boosting() -> dict:
    return {"ada_clf": AdaBoostClassifier(n_estimators=120, random_state=RND),
            "gb_clf": GradientBoostingClassifier(n_estimators=120, random_state=RND),
            "hgb_clf": HistGradientBoostingClassifier(max_iter=150, random_state=RND)}


def _stack_clf():
    est = [("rf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RND)),
           ("hgb", HistGradientBoostingClassifier(max_iter=100, random_state=RND))]
    return StackingClassifier(estimators=est, final_estimator=LogisticRegression(max_iter=2000), cv=3, n_jobs=-1)


def _ebm_clf() -> dict:
    if not HAS_INT:
        return {}
    from interpret.glassbox import ExplainableBoostingClassifier
    return {"ebm_clf": ExplainableBoostingClassifier(max_rounds=2000, outer_bags=8, random_state=RND, n_jobs=1)}


def _xgb_clf() -> dict:
    if not HAS_XGB:
        return {}
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.9,
                      colsample_bytree=0.9, reg_lambda=1.0, eval_metric="logloss", n_jobs=-1, random_state=RND)
    return {"xgb_clf": m}


def _lgbm_clf() -> dict:
    if not HAS_LGB:
        return {}
    from lightgbm import LGBMClassifier
    return {"lgbm_clf": LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=-1, random_state=RND)}


def _cat_clf() -> dict:
    if not HAS_CAT:
        return {}
    from catboost import CatBoostClassifier
    return {"cat_clf": CatBoostClassifier(depth=6, learning_rate=0.05, iterations=400, verbose=False, random_state=RND)}


def get_models_clf() -> dict:
    """Классификация: все семейства (суффикс _clf)."""
    return _merge(_clf_baselines(), _clf_knn_svc(), _clf_tree_mlp(), _clf_bag_trees(),
                  _clf_boosting(), {"stack_clf": _stack_clf()},
                  _ebm_clf(), _xgb_clf(), _lgbm_clf(), _cat_clf())


# --- regression builders ---
def _reg_baselines() -> dict:
    return {"dummy_reg": DummyRegressor(strategy="mean"), "linear_reg": LinearRegression(),
            "ridge_reg": Ridge()}


def _reg_regularized() -> dict:
    return {"lasso_reg": Lasso(max_iter=5000, random_state=RND),
            "elastic_reg": ElasticNet(max_iter=5000, random_state=RND),
            "huber_reg": HuberRegressor(max_iter=1000)}


def _reg_local() -> dict:
    return {"knn_reg": KNeighborsRegressor(weights="distance"), "svr_reg": SVR(kernel="rbf"),
            "tree_reg": DecisionTreeRegressor(random_state=RND),
            "mlp_reg": MLPRegressor(hidden_layer_sizes=(48,), max_iter=2000, early_stopping=True, random_state=RND)}


def _reg_bag_trees() -> dict:
    return {"bag_reg": BaggingRegressor(n_estimators=120, random_state=RND, n_jobs=-1),
            "rf_reg": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RND),
            "et_reg": ExtraTreesRegressor(n_estimators=200, n_jobs=-1, random_state=RND)}


def _reg_boosting() -> dict:
    return {"ada_reg": AdaBoostRegressor(n_estimators=120, random_state=RND),
            "gb_reg": GradientBoostingRegressor(n_estimators=120, random_state=RND),
            "hgb_reg": HistGradientBoostingRegressor(max_iter=150, random_state=RND)}


def _poly_ridge():
    return Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)), ("ridge", Ridge())])


def _spline_pipe():
    return Pipeline([("splinetransformer", SplineTransformer(n_knots=5, degree=3)), ("ridge", Ridge())])


def _gpr_model():
    return GaussianProcessRegressor(kernel=C(1.0) * RBF(1.0), random_state=RND)


def _reg_transforms() -> dict:
    return {"poly_ridge_reg": _poly_ridge(), "spline_reg": _spline_pipe(),
            "gpr_reg": _gpr_model(), "plsr_reg": PLSRegression(n_components=2)}


def _stack_reg():
    est = [("rf", RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=RND)),
           ("hgb", HistGradientBoostingRegressor(max_iter=100, random_state=RND))]
    return StackingRegressor(estimators=est, final_estimator=Ridge(), cv=3, n_jobs=-1)


def _ebm_reg() -> dict:
    if not HAS_INT:
        return {}
    from interpret.glassbox import ExplainableBoostingRegressor
    return {"ebm_reg": ExplainableBoostingRegressor(max_rounds=2000, outer_bags=8, random_state=RND, n_jobs=1)}


def _xgb_reg() -> dict:
    if not HAS_XGB:
        return {}
    from xgboost import XGBRegressor
    m = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.9,
                     colsample_bytree=0.9, reg_lambda=1.0, n_jobs=-1, random_state=RND)
    return {"xgb_reg": m}


def _lgbm_reg() -> dict:
    if not HAS_LGB:
        return {}
    from lightgbm import LGBMRegressor
    return {"lgbm_reg": LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=-1, random_state=RND)}


def _cat_reg() -> dict:
    if not HAS_CAT:
        return {}
    from catboost import CatBoostRegressor
    return {"cat_reg": CatBoostRegressor(depth=6, learning_rate=0.05, iterations=400, verbose=False, random_state=RND)}


def get_models_reg() -> dict:
    """Регрессия: все семейства (суффикс _reg)."""
    return _merge(_reg_baselines(), _reg_regularized(), _reg_local(), _reg_bag_trees(),
                  _reg_boosting(), _reg_transforms(), {"stack_reg": _stack_reg()},
                  _ebm_reg(), _xgb_reg(), _lgbm_reg(), _cat_reg())
