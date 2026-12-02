"""Per-attribute classification metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def attribute_metrics(y_true: np.ndarray, y_pred: np.ndarray, attributes: Sequence[str]) -> dict[str, float]:
    """Accuracy and macro-F1 for each attribute column, plus their means.

    Args:
        y_true, y_pred: arrays of shape ``[N, num_attributes]`` (class indices or names).
        attributes: column names, in the same order as the array columns.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != len(attributes):
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape} for {len(attributes)} attributes")
    out: dict[str, float] = {}
    for i, attr in enumerate(attributes):
        out[f"{attr}/accuracy"] = float(accuracy_score(y_true[:, i], y_pred[:, i]))
        out[f"{attr}/macro_f1"] = float(f1_score(y_true[:, i], y_pred[:, i], average="macro", zero_division=0))
    out["mean_accuracy"] = float(np.mean([out[f"{a}/accuracy"] for a in attributes]))
    out["mean_macro_f1"] = float(np.mean([out[f"{a}/macro_f1"] for a in attributes]))
    out["exact_match"] = float(np.mean(np.all(y_true == y_pred, axis=1)))
    return out
