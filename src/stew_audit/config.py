"""Frozen configuration for the STEW shortcut audit (see plan/protocol.md)."""

from dataclasses import dataclass, field
from typing import Dict, Tuple

CHANNELS: Tuple[str, ...] = (
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
)
BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
SFREQ: float = 128.0
REST, TASK = 0, 1


@dataclass(frozen=True)
class PreprocConfig:
    """Band-pass and referencing settings (protocol P0)."""

    l_freq: float = 1.0
    h_freq: float = 45.0
    average_reference: bool = True


@dataclass(frozen=True)
class WindowConfig:
    """Windowing settings: 2-s windows, optional 50% overlap."""

    length: int = 256
    step: int = 256


@dataclass(frozen=True)
class FeatureSubsets:
    """Channel x band subsets for the artefact decomposition (E4)."""

    art_channels: Tuple[str, ...] = ("AF3", "AF4", "F7", "F8", "T7", "T8")
    art_bands: Tuple[str, ...] = ("delta", "gamma")
    cort_channels: Tuple[str, ...] = ("F3", "F4", "P7", "P8", "O1", "O2")
    cort_bands: Tuple[str, ...] = ("theta", "alpha")


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level settings shared by all experiments."""

    seed: int = 42
    n_boot: int = 10_000
    n_folds_random: int = 5
    temporal_train_frac: float = 0.7
    calib_windows: int = 15
    stream_n: int = 40
    stream_props: Tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
    stream_draws: int = 20
    rating_bins: Tuple[int, ...] = (3, 6)  # 1-3 low, 4-6 moderate, 7-9 high
    channel_model: str = "bp_lr"  # E6 / E6b
    channel_k: int = 2  # E6 greedy selection size
    preproc: PreprocConfig = field(default_factory=PreprocConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    subsets: FeatureSubsets = field(default_factory=FeatureSubsets)
