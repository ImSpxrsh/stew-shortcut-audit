"""Smoke tests on synthetic STEW-format data."""

from pathlib import Path

import numpy as np
import pytest

from stew_audit.config import ExperimentConfig
from stew_audit.data import build_windows, load_stew
from stew_audit.evaluate import loso_splits, temporal_split
from stew_audit.synthetic import write_synthetic_stew


@pytest.fixture(scope="module")
def synth(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_synthetic_stew(tmp_path_factory.mktemp("stew"), n_subjects=4, seconds=30)


def test_loader_rejects_duplicates(synth: Path) -> None:
    dup = synth / "copy"
    dup.mkdir(exist_ok=True)
    (dup / "sub01_lo.txt").write_bytes((synth / "sub01_lo.txt").read_bytes())
    with pytest.raises(ValueError):
        load_stew(synth)
    (dup / "sub01_lo.txt").unlink()


def test_splits_do_not_leak(synth: Path) -> None:
    cfg = ExperimentConfig()
    ws, _ = build_windows(synth, cfg.preproc, cfg.window)
    for train, test in loso_splits(ws.subject):
        assert not set(ws.subject[train]) & set(ws.subject[test])
    (train, test), = temporal_split(ws, 0.7)
    for s in np.unique(ws.subject):
        for c in (0, 1):
            tr = ws.position[train][(ws.subject[train] == s) & (ws.condition[train] == c)]
            te = ws.position[test][(ws.subject[test] == s) & (ws.condition[test] == c)]
            assert tr.max() + 1 < te.min()


def test_e6_selection_ignores_held_out_subject(tmp_path: Path) -> None:
    """Planting a perfect signal in one subject must not change that subject's own channel choice."""
    from stew_audit.config import CHANNELS
    from stew_audit.data import WindowSet
    from stew_audit.exp_channels import run_e6
    from stew_audit.features import band_power

    data = write_synthetic_stew(tmp_path, n_subjects=5, seconds=40)
    cfg = ExperimentConfig(n_boot=20)
    ws, _ = build_windows(data, cfg.preproc, cfg.window)
    bp = band_power(ws.X)
    _, base = run_e6(ws, {"bp": bp}, cfg)
    chosen = base[base.part == "greedy"].set_index("subject")["channel"]
    rng = np.random.default_rng(0)
    target = int(np.unique(ws.subject)[0])
    mask = ws.subject == target
    bp3 = bp.copy().reshape(len(ws), len(CHANNELS), -1)
    bp3[mask] = rng.standard_normal(bp3[mask].shape) * 50
    bp3[mask, CHANNELS.index("T7"), :] = ws.condition[mask][:, None] * 100.0
    ws_p = WindowSet(ws.X, ws.subject, ws.condition, ws.position, ws.n_in_recording, ws.rating)
    _, pert = run_e6(ws_p, {"bp": bp3.reshape(len(ws), -1)}, cfg)
    assert pert[pert.part == "greedy"].set_index("subject")["channel"][target] == chosen[target]
