"""Split generators and out-of-fold evaluation."""

import logging
from typing import Iterator, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from .data import WindowSet
from .models import ModelFactory

logger = logging.getLogger(__name__)
Split = Tuple[np.ndarray, np.ndarray]


def random_splits(n: int, k: int, seed: int, y: np.ndarray | None = None) -> List[Split]:
    """Window-level random K-fold (stratified when labels are given)."""
    idx = np.arange(n)
    if y is not None:
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in cv.split(idx, y)]
    cv = KFold(n_splits=k, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in cv.split(idx)]


def temporal_split(ws: WindowSet, train_frac: float, gap: int = 1) -> List[Split]:
    """Early windows of every recording train, later windows test."""
    cut = np.floor(train_frac * ws.n_in_recording).astype(int)
    train = np.where(ws.position < cut)[0]
    test = np.where(ws.position >= cut + gap)[0]
    return [(train, test)]


def loso_splits(subject: np.ndarray) -> Iterator[Split]:
    """Leave-one-subject-out splits."""
    for s in np.unique(subject):
        yield np.where(subject != s)[0], np.where(subject == s)[0]


def out_of_fold(
    feats: np.ndarray, y: np.ndarray, splits: List[Split] | Iterator[Split],
    model: str, seed: int,
) -> np.ndarray:
    """Fit on each train split and predict its test split.

    Returns:
        Predictions for every window (-1 where a window was never tested).
    """
    pred = np.full(len(y), -1, dtype=int)
    for train, test in splits:
        clf = ModelFactory(model, seed)
        clf.fit(feats[train], y[train])
        pred[test] = clf.predict(feats[test])
    return pred


def per_subject_accuracy(y: np.ndarray, pred: np.ndarray, subject: np.ndarray) -> pd.Series:
    """Accuracy per subject over the windows that were tested."""
    tested = pred >= 0
    frame = pd.DataFrame({"s": subject[tested], "ok": (pred[tested] == y[tested])})
    return frame.groupby("s")["ok"].mean()
