"""E4 (artefact decomposition) and E5 (normalisation / class-balance leakage)."""

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import REST, TASK, ExperimentConfig
from .data import WindowSet
from .evaluate import loso_splits, out_of_fold, per_subject_accuracy
from .features import eog_proxies, select_bp
from .models import ModelFactory
from .normalize import normalise, normalise_by_subject
from .stats import holm, summarise, wilcoxon_paired

logger = logging.getLogger(__name__)
Feats = Dict[str, np.ndarray]
Result = Tuple[Dict, pd.DataFrame]


def run_e4(ws: WindowSet, feats: Feats, cfg: ExperimentConfig) -> Result:
    """LOSO rest vs task from all features, artefact-prone features, or cortical features."""
    bp = feats["bp"]
    sub = cfg.subsets
    art, _ = select_bp(bp, sub.art_channels, sub.art_bands)
    art = np.hstack([art, eog_proxies(ws.X)])
    cort, _ = select_bp(bp, sub.cort_channels, sub.cort_bands)
    sets = {"ALL": bp, "ART": art, "CORT": cort}
    rows: List[Dict] = []
    splits = list(loso_splits(ws.subject))
    for model in ("bp_lr", "bp_hgb"):
        for name, x in sets.items():
            pred = out_of_fold(x, ws.condition, splits, model, cfg.seed)
            for subj, val in per_subject_accuracy(ws.condition, pred, ws.subject).items():
                rows.append({"model": model, "set": name, "n_feat": x.shape[1], "subject": int(subj), "score": float(val)})
            logger.info("E4 %s %s done", model, name)
    frame = pd.DataFrame(rows)
    summary: Dict = {}
    pvals: Dict[str, float] = {}
    for model in ("bp_lr", "bp_hgb"):
        piv = frame[frame.model == model].pivot(index="subject", columns="set", values="score")
        for name in sets:
            summary[f"{model}/{name}"] = summarise(piv[name], cfg.n_boot, cfg.seed)
        all_m = piv["ALL"].mean()
        summary[f"{model}/art_share"] = float((piv["ART"].mean() - 0.5) / max(all_m - 0.5, 1e-9))
        summary[f"{model}/cort_share"] = float((piv["CORT"].mean() - 0.5) / max(all_m - 0.5, 1e-9))
        pvals[f"{model}/ART_vs_ALL"] = wilcoxon_paired(piv["ART"], piv["ALL"])
        pvals[f"{model}/CORT_vs_ALL"] = wilcoxon_paired(piv["CORT"], piv["ALL"])
        pvals[f"{model}/ART_vs_CORT"] = wilcoxon_paired(piv["ART"], piv["CORT"])
    summary["p_holm"] = holm(pvals)
    return summary, frame


def _feasible_stream(cfg: ExperimentConfig, n_rest: int, n_task: int) -> int:
    """Largest stream length <= cfg.stream_n that every task proportion can fill."""
    n = cfg.stream_n
    for p in cfg.stream_props:
        while int(round(p * n)) > n_task or n - int(round(p * n)) > n_rest:
            n -= 1
    if n < cfg.stream_n:
        logger.warning("Stream length reduced from %d to %d (pools: rest %d, task %d)", cfg.stream_n, n, n_rest, n_task)
    return n


def _balanced(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def run_e5(ws: WindowSet, feats: Feats, cfg: ExperimentConfig) -> Result:
    """Does per-subject normalisation exploit the test subject's 50/50 class balance?

    N0 = none; N1 = statistics from the evaluated stream itself (common practice);
    N3 = statistics from a 30-s rest calibration segment only. Training subjects
    are normalised with the same procedure as test subjects.
    """
    y, subj = ws.condition, ws.subject
    calib = (y == REST) & (ws.position < cfg.calib_windows)
    everything = np.ones(len(y), dtype=bool)
    rows: List[Dict] = []
    for model, kind in (("ts_lr", "cov"), ("bp_lr", "bp")):
        f = feats[kind]
        train_versions = {
            "N0": f,
            "N1": normalise_by_subject(f, kind, subj, everything),
            "N3": normalise_by_subject(f, kind, subj, calib),
        }
        for method, f_train in train_versions.items():
            for s in np.unique(subj):
                train = subj != s
                clf = ModelFactory(model, cfg.seed)
                clf.fit(f_train[train], y[train])
                rest_pool = np.where((subj == s) & (y == REST) & (ws.position > cfg.calib_windows))[0]
                task_pool = np.where((subj == s) & (y == TASK))[0]
                calib_ref = f[(subj == s) & calib]
                n_stream = _feasible_stream(cfg, len(rest_pool), len(task_pool))
                for p in cfg.stream_props:
                    n_task = int(round(p * n_stream))
                    n_rest = n_stream - n_task
                    scores = []
                    for d in range(cfg.stream_draws):
                        rng = np.random.default_rng([cfg.seed, int(s), int(p * 100), d])
                        idx = np.concatenate([
                            rng.choice(rest_pool, n_rest, replace=False),
                            rng.choice(task_pool, n_task, replace=False),
                        ])
                        ref = {"N0": None, "N1": f[idx], "N3": calib_ref}[method]
                        pred = clf.predict(normalise(f[idx], kind, ref))
                        scores.append(_balanced(y[idx], pred))
                    rows.append({"model": model, "method": method, "subject": int(s), "p_task": p, "score": float(np.mean(scores))})
            logger.info("E5 %s %s done", model, method)
    frame = pd.DataFrame(rows)
    summary: Dict = {}
    pvals: Dict[str, float] = {}
    for (model, method, p), grp in frame.groupby(["model", "method", "p_task"]):
        summary[f"{model}/{method}/p={p}"] = summarise(grp["score"], cfg.n_boot, cfg.seed)
    for (model, method), grp in frame.groupby(["model", "method"]):
        piv = grp.pivot(index="subject", columns="p_task", values="score")
        for p_ext in (min(cfg.stream_props), max(cfg.stream_props)):
            pvals[f"{model}/{method}/p0.5_vs_p{p_ext}"] = wilcoxon_paired(piv[0.5], piv[p_ext])
    summary["p_holm"] = holm(pvals)
    return summary, frame
