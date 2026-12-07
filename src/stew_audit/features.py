"""Feature extractors: log band power and spatial covariance."""

import logging
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from pyriemann.estimation import Covariances
from scipy.signal import welch

from .config import BANDS, CHANNELS, SFREQ

logger = logging.getLogger(__name__)
FEATURE_FACTORY: Dict[str, Callable[[np.ndarray], np.ndarray]] = {}


def register_feature(name: str) -> Callable:
    """Register a feature extractor under a name."""
    def decorator(fn: Callable[[np.ndarray], np.ndarray]) -> Callable:
        FEATURE_FACTORY[name] = fn
        return fn
    return decorator


def band_power_names() -> List[str]:
    """Column names of the band-power matrix, channel-major."""
    return [f"{ch}_{band}" for ch in CHANNELS for band in BANDS]


@register_feature("bp")
def band_power(X: np.ndarray) -> np.ndarray:
    """Log10 Welch band power per channel and band.

    Args:
        X: Windows, shape (n, channels, samples).

    Returns:
        Array of shape (n, channels * bands), ordered as band_power_names().
    """
    freqs, psd = welch(X, fs=SFREQ, nperseg=int(SFREQ), noverlap=int(SFREQ) // 2, axis=-1)
    cols = []
    for lo, hi in BANDS.values():
        sel = (freqs >= lo) & (freqs < hi)
        cols.append(np.log10(psd[..., sel].mean(axis=-1) + 1e-12))
    return np.stack(cols, axis=-1).reshape(X.shape[0], -1)


@register_feature("cov")
def covariance(X: np.ndarray) -> np.ndarray:
    """OAS-shrunk spatial covariance, shape (n, channels, channels)."""
    return Covariances(estimator="oas").transform(X)


@register_feature("raw")
def raw(X: np.ndarray) -> np.ndarray:
    """Raw windows, unchanged (for EEGNet)."""
    return X


def eog_proxies(X: np.ndarray) -> np.ndarray:
    """Ocular proxies: F7-F8 bipolar delta power and mean AF3/AF4 delta power."""
    idx = {ch: i for i, ch in enumerate(CHANNELS)}
    lo, hi = BANDS["delta"]
    heog = X[:, idx["F7"], :] - X[:, idx["F8"], :]
    veog = 0.5 * (X[:, idx["AF3"], :] + X[:, idx["AF4"], :])
    out = []
    for sig in (heog, veog):
        freqs, psd = welch(sig, fs=SFREQ, nperseg=int(SFREQ), axis=-1)
        sel = (freqs >= lo) & (freqs < hi)
        out.append(np.log10(psd[:, sel].mean(axis=-1) + 1e-12))
    return np.stack(out, axis=1)


def select_bp(bp: np.ndarray, channels: Sequence[str], bands: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """Pick band-power columns for given channels and bands."""
    names = band_power_names()
    wanted = [f"{ch}_{b}" for ch in channels for b in bands]
    cols = [names.index(w) for w in wanted]
    return bp[:, cols], wanted


def FeatureFactory(name: str) -> Callable[[np.ndarray], np.ndarray]:
    """Return a registered feature extractor.

    Raises:
        KeyError: If the name is not registered.
    """
    if name not in FEATURE_FACTORY:
        raise KeyError(f"Unknown feature '{name}'; known: {sorted(FEATURE_FACTORY)}")
    return FEATURE_FACTORY[name]
