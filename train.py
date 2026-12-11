"""Обучение: CV-сравнение + Optuna-тюнинг + финальный fit (train-only препроцессинг)."""
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from common import HAS_IMB, HAS_OPT, RND
from optuna_configs import NO_TUNE, apply_params, suggest

SCORING = {"clf": "f1_weighted", "reg": "neg_root_mean_squared_error"}


def make_pipe_clf(pre, model, use_smote=False):
    if use_smote and HAS_IMB:
        try:
            from imblearn.pipeline import Pipeline as ImbPipeline
            from imblearn.over_sampling import SMOTE
            return ImbPipeline([("pre", pre), ("sm", SMOTE(random_state=RND)), ("clf", model)])
        except Exception:
            pass
    return Pipeline([("pre", pre), ("clf", model)])


def make_pipe_reg(pre, model):
    return Pipeline([("pre", pre), ("reg", model)])


def split_clf(X, y, test_size, seed=RND):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def split_reg(X, y, test_size, seed=RND):
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def cv_compare(pipes: dict, Xtr, ytr, task: str, cv_splits=5) -> pd.DataFrame:
    cv = (StratifiedKFold(cv_splits, shuffle=True, random_state=RND) if task == "clf"
          else KFold(cv_splits, shuffle=True, random_state=RND))
    rows = []
    for n, p in pipes.items():
        s = cross_validate(p, Xtr, ytr, cv=cv, scoring=SCORING[task], n_jobs=-1)
        rows.append((n, s["test_score"].mean(), s["test_score"].std()))
    tab = pd.DataFrame(rows, columns=["model", "cv_mean", "cv_std"]).sort_values("cv_mean", ascending=False)
    print(f"[CV:{SCORING[task]}]\n{tab}\n")
    return tab


def tune_optuna(models_fn, pre, Xtr, ytr, tune_name: str, task: str, trials: int, use_smote=False) -> dict:
    """Тюнинг топ-1 модели по optuna_configs. Возвращает best_params."""
    if not HAS_OPT or trials <= 0 or tune_name in NO_TUNE:
        return {}
    import optuna
    scoring = SCORING[task]
    mk = make_pipe_clf if task == "clf" else make_pipe_reg

    def obj(trial):
        md = models_fn()[tune_name]
        apply_params(md, tune_name, suggest(trial, tune_name))
        kw = {"use_smote": use_smote} if task == "clf" else {}
        s = cross_validate(mk(pre, md, **kw), Xtr, ytr, cv=3, scoring=scoring, n_jobs=-1)
        return s["test_score"].mean()

    st = optuna.create_study(direction="maximize")
    st.optimize(obj, n_trials=trials, show_progress_bar=False)
    print(f"[OPTUNA] {tune_name} best={st.best_value:.4f} params={st.best_params}")
    return {"params": st.best_params, "study": st}


def save_optuna_plots(study, out: str) -> None:
    try:
        import optuna.visualization.matplotlib as ovm
        from common import save
        save(ovm.plot_optimization_history(study), f"{out}/08_optuna_hist.png")
        save(ovm.plot_param_importances(study), f"{out}/09_optuna_params.png")
    except Exception as e:
        print(f"[OPTUNA-PLOT] skip: {e}")
