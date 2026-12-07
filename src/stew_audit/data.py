"""Load STEW recordings, preprocess them and cut them into windows."""

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mne
import numpy as np
import pandas as pd

from .config import CHANNELS, REST, SFREQ, TASK, PreprocConfig, WindowConfig

logger = logging.getLogger(__name__)
_FILE_RE = re.compile(r"^sub(\d+)_(lo|hi)\.txt$", re.IGNORECASE)


@dataclass(frozen=True)
class Recording:
    """One continuous STEW recording (channels x samples)."""

    subject: int
    condition: int
    signal: np.ndarray
    rating: Optional[int]


@dataclass(frozen=True)
class WindowSet:
    """Windowed data with per-window metadata."""

    X: np.ndarray            # (n, channels, samples)
    subject: np.ndarray      # (n,)
    condition: np.ndarray    # (n,) 0 = rest, 1 = task
    position: np.ndarray     # (n,) window index within its recording
    n_in_recording: np.ndarray  # (n,) number of windows in that recording
    rating: np.ndarray       # (n,) 1-9, or -1 if missing

    def subset(self, mask: np.ndarray) -> "WindowSet":
        """Return the windows selected by a boolean or index mask."""
        return WindowSet(
            self.X[mask], self.subject[mask], self.condition[mask],
            self.position[mask], self.n_in_recording[mask], self.rating[mask],
        )

    def __len__(self) -> int:
        return int(self.X.shape[0])


def _read_matrix(path: Path) -> np.ndarray:
    """Read a whitespace- or comma-separated numeric matrix."""
    frame = pd.read_csv(path, sep=r"[\s,]+", header=None, engine="python")
    frame = frame.dropna(axis=1, how="all")
    return frame.to_numpy(dtype=np.float64)


def read_ratings(path: Path) -> Dict[int, Tuple[Optional[int], Optional[int]]]:
    """Parse ratings.txt into {subject: (rest_rating, task_rating)}."""
    ratings: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
    for line in path.read_text().splitlines():
        nums = [int(v) for v in re.findall(r"\d+", line)]
        if len(nums) >= 3:
            ratings[nums[0]] = (nums[1], nums[2])
    return ratings


def dataset_hash(paths: List[Path]) -> str:
    """SHA256 over all recording files, for the experiment log."""
    sha = hashlib.sha256()
    for path in sorted(paths):
        sha.update(path.read_bytes())
    return sha.hexdigest()[:12]


def load_stew(data_dir: Path) -> Tuple[List[Recording], str]:
    """Find and load every subNN_lo/hi.txt file under data_dir.

    Returns:
        The recordings (channels x samples, raw units) and a dataset hash.

    Raises:
        FileNotFoundError: If no STEW recordings are found.
    """
    files = [p for p in data_dir.rglob("*.txt")
             if _FILE_RE.search(p.name) and "__MACOSX" not in p.parts]
    if not files:
        raise FileNotFoundError(f"No subNN_lo/hi.txt files under {data_dir}")
    keys = [_FILE_RE.search(p.name).groups() for p in files]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate subject/condition recordings found; refusing to load")
    rating_files = [p for p in data_dir.rglob("ratings.txt") if "__MACOSX" not in p.parts]
    if len(rating_files) != 1:
        raise FileNotFoundError(f"Expected exactly one ratings.txt, found {len(rating_files)}")
    ratings = read_ratings(rating_files[0])
    recordings: List[Recording] = []
    for path in sorted(files):
        match = _FILE_RE.search(path.name)
        subject, kind = int(match.group(1)), match.group(2).lower()
        cond = REST if kind == "lo" else TASK
        mat = _read_matrix(path)
        if mat.shape[1] != len(CHANNELS):
            raise ValueError(f"{path.name}: expected 14 columns, got {mat.shape}")
        pair = ratings.get(subject, (None, None))
        recordings.append(Recording(subject, cond, mat.T.copy(), pair[cond]))
    logger.info("Loaded %d recordings from %d files", len(recordings), len(files))
    return recordings, dataset_hash(files)


def preprocess(rec: Recording, cfg: PreprocConfig) -> Recording:
    """Band-pass filter and re-reference one recording."""
    sig = mne.filter.filter_data(
        rec.signal, SFREQ, cfg.l_freq, cfg.h_freq, verbose=False
    )
    if cfg.average_reference:
        sig = sig - sig.mean(axis=0, keepdims=True)
    return Recording(rec.subject, rec.condition, sig, rec.rating)


def make_windows(recordings: List[Recording], cfg: WindowConfig) -> WindowSet:
    """Cut each recording into fixed-length windows."""
    xs, subj, cond, pos, nrec, rat = [], [], [], [], [], []
    for rec in recordings:
        n_samples = rec.signal.shape[1]
        starts = np.arange(0, n_samples - cfg.length + 1, cfg.step)
        for i, s in enumerate(starts):
            xs.append(rec.signal[:, s:s + cfg.length])
            subj.append(rec.subject)
            cond.append(rec.condition)
            pos.append(i)
            nrec.append(len(starts))
            rat.append(rec.rating if rec.rating is not None else -1)
    return WindowSet(
        np.stack(xs).astype(np.float64), np.array(subj), np.array(cond),
        np.array(pos), np.array(nrec), np.array(rat),
    )


def build_windows(
    data_dir: Path, preproc: PreprocConfig, window: WindowConfig
) -> Tuple[WindowSet, str]:
    """Load, preprocess and window the full dataset."""
    recordings, digest = load_stew(data_dir)
    cleaned = [preprocess(r, preproc) for r in recordings]
    return make_windows(cleaned, window), digest
