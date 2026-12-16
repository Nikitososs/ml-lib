"""Совместимость: `import ml; ml.run/run_clf/run_reg(...)` — тонкий фасад над pipeline."""
import paths
from pipeline import run, run_clf, run_reg

__all__ = ["run", "run_clf", "run_reg"]
