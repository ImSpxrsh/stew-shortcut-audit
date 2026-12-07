"""Synthetic STEW-format data for smoke tests (never used for results)."""

from pathlib import Path

import numpy as np

from .config import SFREQ


def write_synthetic_stew(out_dir: Path, n_subjects: int = 8, seconds: float = 60.0, seed: int = 0) -> Path:
    """Write subNN_lo/hi.txt and ratings.txt with a subject fingerprint,
    a task effect (frontal theta, lateral slow 'EOG' waves) and slow drift.

    Returns:
        The directory written to.
    """
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(seconds * SFREQ)
    t = np.arange(n) / SFREQ
    lines = []
    for s in range(1, n_subjects + 1):
        mix = np.eye(14) + 0.4 * rng.standard_normal((14, 14))
        alpha_f = 9.0 + 2.0 * rng.random()
        for kind in ("lo", "hi"):
            src = np.cumsum(rng.standard_normal((14, n)), axis=1) * 0.05 + rng.standard_normal((14, n))
            src[6:9] += (2.0 if kind == "lo" else 1.0) * np.sin(2 * np.pi * alpha_f * t)
            if kind == "hi":
                src[[0, 2, 11, 13]] += 1.0 * np.sin(2 * np.pi * 6.0 * t)
                src[[1, 12]] += 3.0 * np.sin(2 * np.pi * 0.7 * t + rng.random())
            gain = np.linspace(1.0, 1.15, n) * (1.1 if kind == "hi" else 1.0)
            sig = (mix @ src) * gain + 4000.0
            np.savetxt(out_dir / f"sub{s:02d}_{kind}.txt", sig.T, fmt="%.4f")
        lines.append(f"{s}, {rng.integers(1, 5)}, {rng.integers(4, 10)}")
    (out_dir / "ratings.txt").write_text("\n".join(lines) + "\n")
    return out_dir
