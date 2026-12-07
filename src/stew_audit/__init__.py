"""STEW shortcut audit: what do EEG workload classifiers learn?"""

from .config import ExperimentConfig, PreprocConfig, WindowConfig
from .data import WindowSet, build_windows, load_stew
from .exp_identity import run_e1, run_e2, run_e3
from .exp_shortcut import run_e4, run_e5
from .features import FeatureFactory
from .models import ModelFactory

__all__ = [
    "ExperimentConfig",
    "PreprocConfig",
    "WindowConfig",
    "WindowSet",
    "build_windows",
    "load_stew",
    "run_e1",
    "run_e2",
    "run_e3",
    "run_e4",
    "run_e5",
    "FeatureFactory",
    "ModelFactory",
]
