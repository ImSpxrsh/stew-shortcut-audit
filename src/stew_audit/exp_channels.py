"""E6: single-channel LOSO map and greedy two-channel selection (nested LOSO)."""

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import BANDS, CHANNELS, ExperimentConfig
from .data import WindowSet
from .evaluate import loso_splits, out_of_fold, per_subject_accuracy
from .models import ModelFactory
from .stats import summarise

logger = logging.getLogger(__name__)
Result = Tuple[Dict, pd.DataFrame]


def _cols(bp3: np.ndarray, chans: List[int]) -> np.ndarray:
    return bp3[:, chans, :].reshape(bp3.shape[0], -1)


def _inner_score(x: np.ndarray, y: np.ndarray, subj: np.ndarray, model: str, seed: int) -> float:
    pred = out_of_fold(x, y, list(loso_splits(subj)), model, seed)
    return float(per_subject_accuracy(y, pred, subj).mean())


def run_e6(ws: WindowSet, feats: Dict[str, np.ndarray], cfg: ExperimentConfig) -> Result:
    """Which channels carry rest-vs-task information under LOSO?

    Part 1 scores every single channel (5 band powers) under LOSO.
    Part 2 selects k channels greedily with inner LOSO on the training
    subjects only, then tests on the held-out subject.
    """
    bp3 = feats["bp"].reshape(len(ws), len(CHANNELS), len(BANDS))
    y, subj = ws.condition, ws.subject
    model, k = cfg.channel_model, cfg.channel_k
    rows: List[Dict] = []
    for c, name in enumerate(CHANNELS):
        pred = out_of_fold(_cols(bp3, [c]), y, list(loso_splits(subj)), model, cfg.seed)
        for s, v in per_subject_accuracy(y, pred, subj).items():
            rows.append({"part": "single", "channel": name, "subject": int(s), "score": float(v)})
    logger.info("E6 single-channel map done")
    for s in np.unique(subj):
        train = subj != s
        chosen: List[int] = []
        for _ in range(k):
            remaining = [c for c in range(len(CHANNELS)) if c not in chosen]
            scores = [_inner_score(_cols(bp3, chosen + [c])[train], y[train], subj[train], model, cfg.seed)
                      for c in remaining]
            chosen.append(remaining[int(np.argmax(scores))])
        clf = ModelFactory(model, cfg.seed).fit(_cols(bp3, chosen)[train], y[train])
        acc = float(np.mean(clf.predict(_cols(bp3, chosen)[~train]) == y[~train]))
        rows.append({"part": "greedy", "channel": "+".join(CHANNELS[c] for c in chosen), "subject": int(s), "score": acc})
        logger.info("E6 outer subject %d: %s acc %.3f", s, [CHANNELS[c] for c in chosen], acc)
    frame = pd.DataFrame(rows)
    summary: Dict = {}
    single = frame[frame.part == "single"]
    for name, grp in single.groupby("channel"):
        summary[f"single/{name}"] = summarise(grp["score"], cfg.n_boot, cfg.seed)
    greedy = frame[frame.part == "greedy"]
    summary[f"greedy{k}/loso"] = summarise(greedy["score"], cfg.n_boot, cfg.seed)
    counts: Dict[str, int] = {}
    for pair in greedy["channel"]:
        for ch in pair.split("+"):
            counts[ch] = counts.get(ch, 0) + 1
    summary[f"greedy{k}/selection_counts"] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
    unordered = greedy["channel"].map(lambda sel: "+".join(sorted(sel.split("+"))))
    summary[f"greedy{k}/sets"] = unordered.value_counts().to_dict()
    summary[f"greedy{k}/ordered"] = greedy["channel"].value_counts().to_dict()
    return summary, frame


def run_e6_bands(ws: WindowSet, feats: Dict[str, np.ndarray], cfg: ExperimentConfig) -> Result:
    """Exploratory: LOSO accuracy of every single channel x band feature (BP-LR)."""
    bp3 = feats["bp"].reshape(len(ws), len(CHANNELS), len(BANDS))
    y, subj = ws.condition, ws.subject
    splits = list(loso_splits(subj))
    rows: List[Dict] = []
    for c, ch in enumerate(CHANNELS):
        for b, band in enumerate(BANDS):
            pred = out_of_fold(bp3[:, c, b][:, None], y, splits, cfg.channel_model, cfg.seed)
            for s, v in per_subject_accuracy(y, pred, subj).items():
                rows.append({"channel": ch, "band": band, "subject": int(s), "score": float(v)})
    logger.info("E6b channel x band map done")
    frame = pd.DataFrame(rows)
    summary = {f"{ch}/{band}": summarise(g["score"], cfg.n_boot, cfg.seed)
               for (ch, band), g in frame.groupby(["channel", "band"])}
    return summary, frame
