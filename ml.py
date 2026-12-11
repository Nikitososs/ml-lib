"""Universal ML pipeline: regression + classification, CRISP-DM in 1 file.
Covers: EDA / missing / anomalies / features / CV+test / baselines / optuna / interpret.
Only allowed libs: sklearn, xgb/lgbm/catboost, pandas, numpy, matplotlib, seaborn,
missingno, joblib, scipy, pyod, category_encoders, optuna, imbalanced-learn, shap.
Usage: python main.py --data data.csv --target y  (or no args = synthetic demo)
"""
import warnings
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
RND = 42

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, mean_absolute_error, mean_squared_error, r2_score,
                             root_mean_squared_error)
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import missingno as msno; HAS_MSNO = True
except ImportError:
    HAS_MSNO = False
try:
    from xgboost import XGBClassifier, XGBRegressor; HAS_XGB = True
except ImportError:
    HAS_XGB = False
try:
    from lightgbm import LGBMClassifier, LGBMRegressor; HAS_LGB = True
except ImportError:
    HAS_LGB = False
try:
    from catboost import CatBoostClassifier, CatBoostRegressor; HAS_CAT = True
except ImportError:
    HAS_CAT = False
try:
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING); HAS_OPT = True
except ImportError:
    HAS_OPT = False
try:
    import shap; HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline; HAS_IMB = True
except ImportError:
    HAS_IMB = False
try:
    from pyod.models.iforest import IForest; HAS_PYOD = True
except ImportError:
    HAS_PYOD = False


def infer_task(y: pd.Series, task="auto") -> str:
    """Автоопределение типа задачи. Явный task всегда побеждает (как в DOTA specs)."""
    if task != "auto":
        return task
    if y.dtype == object or str(y.dtype) == "category" or str(y.dtype).startswith("bool"):
        return "classification"
    if pd.api.types.is_numeric_dtype(y.dtype) and y.nunique() <= 15:
        return "classification"
    return "regression"


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        # optuna/shap возвращают Figure или Axes — приводим к Figure
        f = getattr(fig, "figure", fig)
        if hasattr(f, "get_figure") and not hasattr(f, "savefig"):
            f = f.get_figure()
        f.tight_layout()
        f.savefig(path, dpi=120)
    except Exception as e:
        print(f"[PLOT] не сохранён {path}: {e}")
    finally:
        plt.close("all")


def eda(df: pd.DataFrame, target: str, out="reports") -> dict:
    """CRISP-DM: Business/Data Understanding. Prints summary + saves plots. Returns info dict."""
    out = Path(out)
    y = df[target]
    X = df.drop(columns=[target])
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    print(f"[EDA] shape={df.shape} | num={len(num)} cat={len(cat)} | target={target}")
    print(f"[EDA] dtypes:\n{df.dtypes}\n\n[EDA] describe:\n{df.describe(include='all').T}\n")
    print(f"[EDA] missing:\n{df.isna().sum()[df.isna().sum() > 0]}\nduplicates={df.duplicated().sum()} | target_nunique={y.nunique()}")
    # 1. missing
    if df.isna().sum().sum() > 0:
        if HAS_MSNO:
            fig, ax = plt.subplots(2, 1, figsize=(10, 7))
            msno.matrix(df, ax=ax[0]); msno.bar(df, ax=ax[1]); fig.suptitle("Missing values")
            _save(fig, out / "01_missing.png")
        else:
            fig, ax = plt.subplots(figsize=(8, 4)); df.isna().mean().sort_values().plot.barh(ax=ax); ax.set_title("Missing rate")
            _save(fig, out / "01_missing.png")
    # 2. target distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    if y.nunique() <= 20:
        sns.countplot(x=y, ax=ax); ax.set_title("Target: class balance")
    else:
        sns.histplot(y.dropna(), kde=True, ax=ax); ax.set_title("Target: distribution")
    _save(fig, out / "02_target.png")
    # 3. numeric distributions + boxes (anomaly preview)
    if num:
        fig, axes = plt.subplots(1, min(4, len(num)), figsize=(12, 3))
        for a, c in zip(np.atleast_1d(axes), num[:4]):
            sns.histplot(X[c].dropna(), kde=True, ax=a); a.set_title(c)
        _save(fig, out / "03_numeric_hist.png")
        fig, axes = plt.subplots(1, min(4, len(num)), figsize=(12, 3))
        for a, c in zip(np.atleast_1d(axes), num[:4]):
            sns.boxplot(x=X[c].dropna(), ax=a); a.set_title(c)
        _save(fig, out / "04_numeric_box.png")
        fig, ax = plt.subplots(figsize=(min(10, 1 + len(num)), min(8, 1 + len(num))))
        sns.heatmap(df[num + [target]].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_title("Correlation")
        _save(fig, out / "05_corr.png")
    # 4. categoricals
    for c in cat[:4]:
        fig, ax = plt.subplots(figsize=(7, 3))
        X[c].value_counts().head(15).plot.bar(ax=ax); ax.set_title(f"Cat: {c}")
        _save(fig, out / f"06_cat_{c}.png")
    return {"num": num, "cat": cat, "missing": df.isna().sum().to_dict()}


def detect_anomalies(X_num: pd.DataFrame, frac=0.02) -> np.ndarray:
    """Isolation-based anomaly flags (1=inlier, -1=outlier). pyod if available, else sklearn."""
    Xn = X_num.fillna(X_num.median(numeric_only=True)).values
    if len(Xn) < 10:
        return np.ones(len(Xn))
    if HAS_PYOD:
        try:
            return np.where(IForest(contamination=frac, random_state=RND).fit_predict(Xn) == 0, -1, 1)
        except Exception:
            pass
    return IsolationForest(contamination=frac, random_state=RND).fit_predict(Xn)


def build_preprocessor(X: pd.DataFrame):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    return pre, num, cat


def get_models(task: str) -> dict:
    """Baselines first, then strong models. All pickle-safe, tuned later via optuna."""
    if task == "classification":
        m = {"dummy": DummyClassifier(strategy="stratified"),
             "logreg": LogisticRegression(max_iter=2000, class_weight="balanced")}
        m["rf"] = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RND, class_weight="balanced")
        if HAS_XGB: m["xgb"] = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, eval_metric="logloss", n_jobs=-1, random_state=RND)
        if HAS_LGB: m["lgbm"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=-1, random_state=RND)
        if HAS_CAT: m["cat"] = CatBoostClassifier(depth=6, learning_rate=0.05, iterations=400, verbose=False, random_state=RND)
    else:
        m = {"dummy": DummyRegressor(strategy="mean"), "linear": LinearRegression(), "ridge": Ridge()}
        m["rf"] = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RND)
        if HAS_XGB: m["xgb"] = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=-1, random_state=RND)
        if HAS_LGB: m["lgbm"] = LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=-1, random_state=RND)
        if HAS_CAT: m["cat"] = CatBoostRegressor(depth=6, learning_rate=0.05, iterations=400, verbose=False, random_state=RND)
    return m


def suggest(trial, name: str, task: str) -> dict:
    if name == "rf":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10)}
    if name in ("xgb", "lgbm", "cat"):
        return {"n_estimators" if name != "cat" else "iterations": trial.suggest_int("n_est", 100, 600),
                "max_depth" if name != "cat" else "depth": trial.suggest_int("depth", 3, 10),
                "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0)} if name != "lgbm" else \
               {"n_estimators": trial.suggest_int("n_est", 100, 600), "num_leaves": trial.suggest_int("leaves", 15, 255),
                "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True)}
    if name == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 10, log=True)}
    if name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 100, log=True)}
    return {}


def apply_params(model, name: str, p: dict):
    m = {"n_est": "iterations" if name == "cat" else "n_estimators", "depth": "depth" if name == "cat" else "max_depth"}
    for k, v in p.items():
        attr = m.get(k, k)
        try:
            model.set_params(**{attr: v})
        except Exception:
            pass
    return model


def make_pipe(pre, model, task: str, use_smote=False):
    """Imbalanced-learn SMOTE only for classification + numeric-safe (applied post-preprocess)."""
    if use_smote and HAS_IMB and task == "classification":
        try:
            return ImbPipeline([("pre", pre), ("sm", SMOTE(random_state=RND)), ("clf", model)])
        except Exception:
            pass
    return Pipeline([("pre", pre), ("clf", model)])


def run(df: pd.DataFrame, target: str, task="auto", test_size=0.2, cv_splits=5,
        trials=30, use_smote=False, drop_anomalies=False, out="reports") -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    info = eda(df, target, out)
    task = infer_task(df[target], task)
    print(f"[TASK] {task}")
    X = df.drop(columns=[target]).copy()
    y = df[target].copy()
    # feature engineering hook: datetime -> year/month; kept universal & tiny
    for c in list(X.columns):
        try:
            if "date" in str(c).lower() or np.issubdtype(np.dtype(X[c].dtype), np.datetime64):
                d = pd.to_datetime(X[c], errors="coerce")
                if d.notna().sum() > 0:
                    X[c + "_year"] = d.dt.year; X[c + "_month"] = d.dt.month
        except Exception:
            pass
    pre, num, cat = build_preprocessor(X)
    strat = y if task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=RND, stratify=strat)
    cv = (StratifiedKFold(cv_splits, shuffle=True, random_state=RND) if task == "classification"
          else KFold(cv_splits, shuffle=True, random_state=RND))
    scoring = "f1_weighted" if task == "classification" else "neg_root_mean_squared_error"
    # anomalies: detect on train numeric, visualize, optionally drop
    if num:
        flags = detect_anomalies(Xtr[num])
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(range(len(flags)), Xtr[num[0]].values if len(num) else range(len(flags)),
                   c=np.where(flags == -1, "red", "steelblue"), s=8, alpha=0.6)
        ax.set_title(f"Anomalies: {(flags == -1).sum()} / {len(flags)} ({num[0] if num else ''})")
        _save(fig, out / "07_anomalies.png")
        print(f"[ANOMALY] outliers={(flags == -1).sum()}")
        if drop_anomalies:
            Xtr, ytr = Xtr.iloc[flags == 1], ytr.iloc[flags == 1]
    # baselines + CV
    models = get_models(task)
    rows = []
    for n, m in models.items():
        s = cross_validate(make_pipe(pre, m, task, use_smote), Xtr, ytr, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append((n, s["test_score"].mean(), s["test_score"].std()))
    cvtab = pd.DataFrame(rows, columns=["model", "cv_mean", "cv_std"]).sort_values("cv_mean", ascending=False)
    print(f"[CV:{scoring}]\n{cvtab}\n")
    best_name = cvtab.iloc[0]["model"]
    # optuna tuning on top-1 non-dummy model
    cand = [r for r in cvtab["model"] if r != "dummy"]
    tune_name = cand[0] if cand else best_name
    best_params, hist = {}, None
    if HAS_OPT and trials > 0 and tune_name not in ("dummy", "linear"):
        def obj(trial):
            md = get_models(task)[tune_name]
            apply_params(md, tune_name, suggest(trial, tune_name, task))
            s = cross_validate(make_pipe(pre, md, task, use_smote), Xtr, ytr, cv=3, scoring=scoring, n_jobs=-1)
            return s["test_score"].mean()
        st = optuna.create_study(direction="maximize")
        st.optimize(obj, n_trials=trials, show_progress_bar=False)
        best_params = st.best_params
        try:
            fig = optuna.visualization.matplotlib.plot_optimization_history(st); _save(fig, out / "08_optuna_hist.png")
            fig = optuna.visualization.matplotlib.plot_param_importances(st); _save(fig, out / "09_optuna_params.png")
        except Exception:
            pass
        print(f"[OPTUNA] {tune_name} best={st.best_value:.4f} params={best_params}")
    # final fit + test
    final = get_models(task)[tune_name]
    apply_params(final, tune_name, best_params)
    pipe = make_pipe(pre, final, task, use_smote)
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    metrics = {}
    if task == "classification":
        from sklearn.metrics import RocCurveDisplay  # local to keep top imports short
        metrics = {"accuracy": accuracy_score(yte, pred), "f1_weighted": f1_score(yte, pred, average="weighted")}
        print(f"[TEST] {metrics}")
        fig, ax = plt.subplots(figsize=(5, 4)); ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax)
        _save(fig, out / "10_confusion.png")
        try:
            fig, ax = plt.subplots(figsize=(5, 4))
            RocCurveDisplay.from_estimator(pipe, Xte, yte, ax=ax); _save(fig, out / "11_roc.png")
        except Exception:
            pass
    else:
        metrics = {"rmse": root_mean_squared_error(yte, pred), "mae": mean_absolute_error(yte, pred), "r2": r2_score(yte, pred)}
        print(f"[TEST] {metrics}")
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].scatter(yte, pred, alpha=0.5); ax[0].plot([yte.min(), yte.max()], [yte.min(), yte.max()], "r--"); ax[0].set(xlabel="true", ylabel="pred", title="Pred vs True")
        sns.residplot(x=pred, y=np.asarray(yte) - np.asarray(pred), ax=ax[1]); ax[1].set_title("Residuals")
        _save(fig, out / "10_regression.png")
    # interpret: permutation + SHAP + builtin importances
    try:
        Xt = pipe[:-1].transform(Xte) if hasattr(pipe, "__getitem__") else pipe.named_steps["pre"].transform(Xte)
        feat = pipe[:-1].get_feature_names_out() if hasattr(pipe[:-1], "get_feature_names_out") else [f"f{i}" for i in range(Xt.shape[1])]
    except Exception:
        Xt, feat = None, None
    try:
        if Xt is not None:
            r = permutation_importance(pipe[-1], Xt, yte, n_repeats=5, random_state=RND, n_jobs=-1)
            imp = pd.Series(r.importances_mean, index=feat).sort_values(ascending=False).head(15)
            fig, ax = plt.subplots(figsize=(7, 5)); imp.sort_values().plot.barh(ax=ax); ax.set_title("Permutation importance (top15)")
            _save(fig, out / "12_permutation.png")
            print(f"[IMPORTANCE]\n{imp.head(10)}")
    except Exception as e:
        print(f"[IMPORTANCE] skip: {e}")
    if HAS_SHAP and Xt is not None:
        try:
            ex = shap.Explainer(pipe[-1], Xt[:min(200, len(Xt))])
            sv = ex(Xt[:min(200, len(Xt))])
            fig = plt.figure(figsize=(8, 5)); shap.plots.beeswarm(sv, max_display=12, show=False)
            _save(fig, out / "13_shap_beeswarm.png")
            fig = plt.figure(figsize=(7, 5)); shap.plots.bar(sv, max_display=12, show=False)
            _save(fig, out / "14_shap_bar.png")
            print("[SHAP] saved beeswarm+bar")
        except Exception as e:
            print(f"[SHAP] skip: {e}")
    joblib.dump(pipe, out / "model.joblib")
    cvtab.to_csv(out / "cv_results.csv", index=False)
    print(f"[SAVE] model.joblib + plots -> {out.resolve()}")
    return {"task": task, "cv": cvtab, "test": metrics, "model": tune_name, "params": best_params}
