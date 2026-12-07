"""Subject-level statistics: bootstrap CIs, Wilcoxon tests, Holm correction."""

import logging
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

logger = logging.getLogger(__name__)


def bootstrap_ci(values: Sequence[float], n_boot: int, seed: int, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Mean and percentile bootstrap CI over subjects."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def wilcoxon_vs(values: Sequence[float], mu: float, alternative: str = "two-sided") -> float:
    """One-sample Wilcoxon signed-rank p-value against mu."""
    d = np.asarray(values, dtype=float) - mu
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, alternative=alternative).pvalue)


def wilcoxon_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d).pvalue)


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values. A NaN p-value is treated as 1 (conservative)."""
    clean = {}
    for key, p in pvals.items():
        if np.isnan(p):
            logger.warning("Holm: NaN p-value for %s treated as 1.0", key)
        clean[key] = 1.0 if np.isnan(p) else float(p)
    items = sorted(clean.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[key] = running
    return out


def summarise(values: Sequence[float], n_boot: int, seed: int) -> Dict[str, float]:
    """Mean, CI and n for a vector of per-subject scores."""
    mean, lo, hi = bootstrap_ci(values, n_boot, seed)
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n": int(len(values))}


def complete_pivot(frame: pd.DataFrame, columns: str, label: str) -> pd.DataFrame:
    """Pivot per-subject scores to subject x `columns`; refuse unpaired subjects."""
    piv = frame.pivot(index="subject", columns=columns, values="score")
    missing = piv.index[piv.isna().any(axis=1)].tolist()
    if missing:
        raise ValueError(f"{label}: unpaired subjects {missing}")
    return piv
