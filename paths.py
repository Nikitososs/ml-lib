"""Добавляет папки этапов (NN_*) в sys.path для коротких импортов."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def add_stage_paths() -> None:
    for d in sorted(ROOT.iterdir()):
        if d.is_dir() and d.name[:2].isdigit() and str(d) not in sys.path:
            sys.path.append(str(d))


add_stage_paths()
