"""Метрики отдельным файлом: metrics_clf / metrics_reg (как mls4 libs/Metrics)."""
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, precision_score,
                             recall_score, r2_score, roc_auc_score, root_mean_squared_error)


def metrics_clf(y_true, y_pred, y_proba=None) -> dict:
    """Метрики классификации + печать. y_proba — для ROC AUC (опционально)."""
    m = {"accuracy": accuracy_score(y_true, y_pred),
         "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
         "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
         "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0)}
    if y_proba is not None:
        try:
            m["roc_auc"] = roc_auc_score(y_true, y_proba, multi_class="ovr")
        except Exception as e:
            print(f"[ROC-AUC] skip: {e}")
    print(f"[TEST] {m}")
    return m


def metrics_reg(y_true, y_pred) -> dict:
    """Метрики регрессии + печать."""
    m = {"rmse": root_mean_squared_error(y_true, y_pred),
         "mae": mean_absolute_error(y_true, y_pred),
         "r2": r2_score(y_true, y_pred)}
    print(f"[TEST] {m}")
    return m
