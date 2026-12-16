"""Train/test-сплит: явные функции _clf / _reg."""
from sklearn.model_selection import train_test_split

import paths
from common import RND


def split_clf(X, y, test_size, seed=RND):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def split_reg(X, y, test_size, seed=RND):
    return train_test_split(X, y, test_size=test_size, random_state=seed)
