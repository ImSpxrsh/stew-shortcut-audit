"""Classifier registry: tangent-space LR, band-power LR, band-power HGB."""

from typing import Callable, Dict

from pyriemann.tangentspace import TangentSpace
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .deep import EEGNetClassifier

MODEL_FACTORY: Dict[str, Callable[[int], ClassifierMixin]] = {}
MODEL_INPUT: Dict[str, str] = {}


def register_model(name: str, feature: str) -> Callable:
    """Register a model constructor and the feature type it consumes."""
    def decorator(fn: Callable[[int], ClassifierMixin]) -> Callable:
        MODEL_FACTORY[name] = fn
        MODEL_INPUT[name] = feature
        return fn
    return decorator


@register_model("ts_lr", feature="cov")
def ts_lr(seed: int) -> Pipeline:
    """Riemannian tangent space, standard scaling, L2 logistic regression."""
    return make_pipeline(
        TangentSpace(metric="riemann"),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=seed),
    )


@register_model("bp_lr", feature="bp")
def bp_lr(seed: int) -> Pipeline:
    """Standard scaling and L2 logistic regression on band power."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=seed),
    )


@register_model("bp_hgb", feature="bp")
def bp_hgb(seed: int) -> HistGradientBoostingClassifier:
    """Histogram gradient boosting, defaults except early stopping off (same in every regime)."""
    return HistGradientBoostingClassifier(early_stopping=False, random_state=seed)


@register_model("eegnet", feature="raw")
def eegnet(seed: int) -> EEGNetClassifier:
    """EEGNet-8,2 on standardised raw windows."""
    return EEGNetClassifier(seed=seed)


def ModelFactory(name: str, seed: int) -> ClassifierMixin:
    """Build a fresh, unfitted model by name.

    Raises:
        KeyError: If the name is not registered.
    """
    if name not in MODEL_FACTORY:
        raise KeyError(f"Unknown model '{name}'; known: {sorted(MODEL_FACTORY)}")
    return MODEL_FACTORY[name](seed)
