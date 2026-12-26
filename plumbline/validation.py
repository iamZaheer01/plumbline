"""Metrics and data splitting."""

import numpy as np


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2)))


def mae(y, pred):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))


def r2_score(y, pred):
    y = np.asarray(y, dtype=float)
    return float(1 - np.sum((y - np.asarray(pred)) ** 2) / np.sum((y - y.mean()) ** 2))


def kfold(n, folds=5, seed=0):
    """Yield (train, test) index arrays. Every row is tested exactly once."""
    if not 2 <= folds <= n:
        raise ValueError(f"folds must be between 2 and {n}, got {folds}")
    parts = np.array_split(np.random.default_rng(seed).permutation(n), folds)
    for i, test in enumerate(parts):
        yield np.concatenate(parts[:i] + parts[i + 1 :]), test
