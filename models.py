"""Модели: явные реестры _clf / _reg с дублированием (без автоопределения задачи).

Покрыты все семейства из DOTA (NB/LDA/logreg/KNN/SVC/дерево/бэггинг/RF/ET/Ada/GB/HGB/MLP),
mls4 (Lasso/Elastic/Poly/SVR/Stacking/...+бустинги) и kanss (Huber/GPR/PLS/Spline/EBM/MLP).
"""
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

from common import HAS_CAT, HAS_INT, HAS_LGB, HAS_XGB, RND


def get_models_clf() -> dict:
    """Классификация: бейслайны + все семейства DOTA (суффикс _clf)."""
    m = {"dummy_clf": DummyClassifier(strategy="stratified"),
         "logreg_clf": LogisticRegression(max_iter=2000, class_weight="balanced"),
         "nb_clf": GaussianNB(),
         "lda_clf": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
         "knn_clf": KNeighborsClassifier(weights="distance"),
         "svc_clf": SVC(kernel="rbf", class_weight="balanced", random_state=RND),
         "tree_clf": DecisionTreeClassifier(class_weight="balanced", random_state=RND),
         "bag_clf": BaggingClassifier(n_estimators=120, random_state=RND, n_jobs=-1),
         "rf_clf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RND, class_weight="balanced"),
         "et_clf": ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=RND, class_weight="balanced"),
         "ada_clf": AdaBoostClassifier(n_estimators=120, random_state=RND),
         "gb_clf": GradientBoostingClassifier(n_estimators=120, random_state=RND),
         "hgb_clf": HistGradientBoostingClassifier(max_iter=150, random_state=RND),
         "mlp_clf": MLPClassifier(hidden_layer_sizes=(48,), max_iter=2000, early_stopping=True, random_state=RND),
         "stack_clf": StackingClassifier(
             estimators=[("rf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RND)),
                         ("hgb", HistGradientBoostingClassifier(max_iter=100, random_state=RND))],
             final_estimator=LogisticRegression(max_iter=2000), cv=3, n_jobs=-1)}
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
    """Регрессия: бейслайны + все семейства mls4/kanss (суффикс _reg)."""
    from sklearn.cross_decomposition import PLSRegression
    m = {"dummy_reg": DummyRegressor(strategy="mean"),
         "linear_reg": LinearRegression(),
         "ridge_reg": Ridge(),
         "lasso_reg": Lasso(max_iter=5000, random_state=RND),
         "elastic_reg": ElasticNet(max_iter=5000, random_state=RND),
         "huber_reg": HuberRegressor(max_iter=1000),
         "knn_reg": KNeighborsRegressor(weights="distance"),
         "svr_reg": SVR(kernel="rbf"),
         "tree_reg": DecisionTreeRegressor(random_state=RND),
         "bag_reg": BaggingRegressor(n_estimators=120, random_state=RND, n_jobs=-1),
         "rf_reg": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RND),
         "et_reg": ExtraTreesRegressor(n_estimators=200, n_jobs=-1, random_state=RND),
         "ada_reg": AdaBoostRegressor(n_estimators=120, random_state=RND),
         "gb_reg": GradientBoostingRegressor(n_estimators=120, random_state=RND),
         "hgb_reg": HistGradientBoostingRegressor(max_iter=150, random_state=RND),
         "mlp_reg": MLPRegressor(hidden_layer_sizes=(48,), max_iter=2000, early_stopping=True, random_state=RND),
         "poly_ridge_reg": Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)), ("ridge", Ridge())]),
         "spline_reg": Pipeline([("splinetransformer", SplineTransformer(n_knots=5, degree=3)), ("ridge", Ridge())]),
         "gpr_reg": GaussianProcessRegressor(kernel=C(1.0) * RBF(1.0), random_state=RND),
         "plsr_reg": PLSRegression(n_components=2),
         "stack_reg": StackingRegressor(
             estimators=[("rf", RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=RND)),
                         ("hgb", HistGradientBoostingRegressor(max_iter=100, random_state=RND))],
             final_estimator=Ridge(), cv=3, n_jobs=-1)}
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
