"""Per-subject normalisation: z-scoring (band power) and re-centering (covariance)."""

from typing import Optional

import numpy as np
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import mean_riemann


def zscore_from(features: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Z-score features with the mean and SD of reference rows.

    Args:
        features: (n, d) rows to transform.
        ref: (m, d) rows that define the statistics.
    """
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0) + 1e-8
    return (features - mu) / sd


def recenter_from(covs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Riemannian re-centering: R^{-1/2} C R^{-1/2}, R = Riemannian mean of ref."""
    w = invsqrtm(mean_riemann(ref))
    return w @ covs @ w


def normalise(feats: np.ndarray, kind: str, ref: Optional[np.ndarray]) -> np.ndarray:
    """Apply the normalisation that matches the feature type.

    Args:
        feats: Band-power rows (n, d) or covariances (n, c, c).
        kind: "bp" or "cov".
        ref: Reference rows of the same type; None means no normalisation.
    """
    if ref is None:
        return feats
    if kind == "bp":
        return zscore_from(feats, ref)
    if kind == "cov":
        return recenter_from(feats, ref)
    raise ValueError(f"Unknown feature kind '{kind}'")


def normalise_by_subject(
    feats: np.ndarray, kind: str, subject: np.ndarray, ref_mask: np.ndarray
) -> np.ndarray:
    """Normalise each subject's rows with statistics from its ref_mask rows."""
    out = np.empty_like(feats)
    for s in np.unique(subject):
        rows = subject == s
        out[rows] = normalise(feats[rows], kind, feats[rows & ref_mask])
    return out
