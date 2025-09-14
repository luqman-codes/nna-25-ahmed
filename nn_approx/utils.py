# nn_approx/utils.py
"""Utility helpers for the nn_approx project."""

from __future__ import annotations
from typing import Tuple
import numpy as np

__all__ = ["set_seed", "train_val_test_split"]

def set_seed(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)

def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
    shuffle: bool = True,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Split arrays into train/val/test according to ratios that sum to 1.0."""
    X = np.asarray(X)
    y = np.asarray(y)
    n = X.shape[0]
    if y.shape[0] != n:
        raise ValueError("X and y must have the same number of samples.")
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("ratios must sum to 1.0")

    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    if shuffle:
        rng.shuffle(idx)

    n_train = int(round(ratios[0] * n))
    n_val   = int(round(ratios[1] * n))
    i_tr = idx[:n_train]
    i_va = idx[n_train:n_train + n_val]
    i_te = idx[n_train + n_val:]

    return (X[i_tr], y[i_tr]), (X[i_va], y[i_va]), (X[i_te], y[i_te])
