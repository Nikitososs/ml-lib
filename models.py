"""Модели: явные реестры _clf / _reg с дублированием (без автоопределения задачи)."""
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

from common import HAS_CAT, HAS_INT, HAS_LGB, HAS_XGB, RND


def get_models_clf() -> dict:
    """Классификация: dummy_clf бейслайн + сильные модели (+ebm_clf из interpret)."""
    m = {"dummy_clf": DummyClassifier(strategy="stratified"),
         "logreg_clf": LogisticRegression(max_iter=2000, class_weight="balanced"),
         "rf_clf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RND, class_weight="balanced")}
    if HAS_INT:
        from interpret.glassbox import ExplainableBoostingClassifier
        # BASE_PARAMS как в kanss: быстрые дефолты вместо библиотечных (max_rounds=50000/outer_bags=14)
        m["ebm_clf"] = ExplainableBoostingClassifier(max_bins=1024, max_rounds=300, outer_bags=4,
                                                     random_state=RND, n_jobs=1)
    if HAS_XGB:
        from xgboost import XGBClassifier
        m["xgb_clf"] = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.9,
                                     colsample_bytree=0.9, reg_lambda=1.0, eval_metric="logloss", n_jobs=-1, random_state=RND)
    if HAS_LGB:
        from lightgbm import LGBMClassifier
        m["lgbm_clf"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=-1, random_state=RND)
    if HAS_CAT:
        from catboost import CatBoostClassifier
        m["cat_clf"] = CatBoostClassifier(depth=6, learning_rate=0.05, iterations=400, verbose=False, random_state=RND)
    return m


def get_models_reg() -> dict:
    """Регрессия: dummy_reg/linear_reg бейслайны + сильные модели."""
    m = {"dummy_reg": DummyRegressor(strategy="mean"),
         "linear_reg": LinearRegression(),
         "ridge_reg": Ridge(),
         "rf_reg": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RND)}
    if HAS_INT:
        from interpret.glassbox import ExplainableBoostingRegressor
        m["ebm_reg"] = ExplainableBoostingRegressor(max_bins=1024, max_rounds=300, outer_bags=4,
                                                    random_state=RND, n_jobs=1)
    if HAS_XGB:
        from xgboost import XGBRegressor
        m["xgb_reg"] = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.9,
                                    colsample_bytree=0.9, reg_lambda=1.0, n_jobs=-1, random_state=RND)
    if HAS_LGB:
        from lightgbm import LGBMRegressor
        m["lgbm_reg"] = LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=-1, random_state=RND)
    if HAS_CAT:
        from catboost import CatBoostRegressor
        m["cat_reg"] = CatBoostRegressor(depth=6, learning_rate=0.05, iterations=400, verbose=False, random_state=RND)
    return m
