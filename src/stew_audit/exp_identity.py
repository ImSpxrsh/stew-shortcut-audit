"""E1 (split protocols), E2 (identity) and E3 (drift) experiments."""

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import REST, TASK, ExperimentConfig
from .data import WindowSet
from .evaluate import (
    loso_splits, out_of_fold, per_subject_accuracy, random_splits, temporal_split,
)
from .models import MODEL_INPUT
from .stats import complete_pivot, holm, summarise, wilcoxon_paired, wilcoxon_vs

logger = logging.getLogger(__name__)
Feats = Dict[str, np.ndarray]
Result = Tuple[Dict, pd.DataFrame]
MODELS: Tuple[str, ...] = ("ts_lr", "bp_lr", "bp_hgb")
E1_MODELS: Tuple[str, ...] = MODELS + ("eegnet",)


def _record(rows: List[Dict], acc: pd.Series, **keys: object) -> None:
    for subj, val in acc.items():
        rows.append({**keys, "subject": int(subj), "score": float(val)})


def run_e1(ws: WindowSet, ws_ov: WindowSet, feats: Feats, feats_ov: Feats, cfg: ExperimentConfig) -> Result:
    """Rest vs task under four split protocols (S1-S4) for every model."""
    rows: List[Dict] = []
    y, y_ov = ws.condition, ws_ov.condition
    for model in E1_MODELS:
        f, f_ov = feats[MODEL_INPUT[model]], feats_ov[MODEL_INPUT[model]]
        protocols = {
            "S1_random_overlap": (f_ov, y_ov, ws_ov.subject, random_splits(len(y_ov), cfg.n_folds_random, cfg.seed, y_ov)),
            "S2_random": (f, y, ws.subject, random_splits(len(y), cfg.n_folds_random, cfg.seed, y)),
            "S3_temporal": (f, y, ws.subject, temporal_split(ws, cfg.temporal_train_frac)),
            "S4_loso": (f, y, ws.subject, list(loso_splits(ws.subject))),
        }
        for name, (x, yy, subj, splits) in protocols.items():
            pred = out_of_fold(x, yy, splits, model, cfg.seed)
            _record(rows, per_subject_accuracy(yy, pred, subj), model=model, split=name)
            logger.info("E1 %s %s done", model, name)
    frame = pd.DataFrame(rows)
    summary: Dict = {}
    for (model, split), grp in frame.groupby(["model", "split"]):
        summary[f"{model}/{split}"] = summarise(grp["score"], cfg.n_boot, cfg.seed)
    pvals: Dict[str, float] = {}
    for model in E1_MODELS:
        piv = complete_pivot(frame[frame.model == model], "split", f"E1 {model}")
        pvals[f"{model}/S2_vs_S4"] = wilcoxon_paired(piv["S2_random"], piv["S4_loso"])
    summary["p_holm"] = holm(pvals)
    return summary, frame


def _rating_class(rating: np.ndarray, bins: Tuple[int, ...]) -> np.ndarray:
    return np.digitize(rating, np.array(bins) + 0.5)


def run_e2(ws: WindowSet, feats: Feats, cfg: ExperimentConfig) -> Result:
    """Subject identification and the rating-label identity shortcut."""
    rows: List[Dict] = []
    summary: Dict = {"chance_subject_id": 1.0 / len(np.unique(ws.subject))}
    for model in ("ts_lr", "bp_lr"):
        f = feats[MODEL_INPUT[model]]
        for cond, label in ((REST, "rest"), (TASK, "task")):
            sel = np.where(ws.condition == cond)[0]
            sub = ws.subset(sel)
            pred = out_of_fold(f[sel], sub.subject, temporal_split(sub, cfg.temporal_train_frac), model, cfg.seed)
            _record(rows, per_subject_accuracy(sub.subject, pred, sub.subject), model=model, test=f"id_within_{label}")
        for tr_c, te_c, label in ((REST, TASK, "rest_to_task"), (TASK, REST, "task_to_rest")):
            tr, te = np.where(ws.condition == tr_c)[0], np.where(ws.condition == te_c)[0]
            pred = out_of_fold(f, ws.subject, [(tr, te)], model, cfg.seed)
            _record(rows, per_subject_accuracy(ws.subject, pred, ws.subject), model=model, test=f"id_cross_{label}")
        rated = np.where(ws.rating > 0)[0]
        sub = ws.subset(rated)
        y3 = _rating_class(sub.rating, cfg.rating_bins)
        f3 = f[rated]
        for split_name, splits in (
            ("rating3_S2_random", random_splits(len(y3), cfg.n_folds_random, cfg.seed, y3)),
            ("rating3_S4_loso", list(loso_splits(sub.subject))),
        ):
            pred = out_of_fold(f3, y3, splits, model, cfg.seed)
            _record(rows, per_subject_accuracy(y3, pred, sub.subject), model=model, test=split_name)
            if model == "ts_lr":
                maj = np.full(len(y3), -1)
                cond_maj = np.full(len(y3), -1)
                for tr, te in splits:
                    maj[te] = np.bincount(y3[tr]).argmax()
                    for c in (REST, TASK):
                        te_c = te[sub.condition[te] == c]
                        cond_maj[te_c] = np.bincount(y3[tr][sub.condition[tr] == c]).argmax()
                _record(rows, per_subject_accuracy(y3, maj, sub.subject), model="majority", test=split_name)
                _record(rows, per_subject_accuracy(y3, cond_maj, sub.subject), model="condition_majority", test=split_name)
        task_sel = np.where(sub.condition == TASK)[0]
        task = sub.subset(task_sel)
        y3t, f3t = y3[task_sel], f3[task_sel]
        for split_name, splits in (
            ("rating3_task_only_S2_random", random_splits(len(y3t), cfg.n_folds_random, cfg.seed, y3t)),
            ("rating3_task_only_S4_loso", list(loso_splits(task.subject))),
        ):
            pred = out_of_fold(f3t, y3t, splits, model, cfg.seed)
            _record(rows, per_subject_accuracy(y3t, pred, task.subject), model=model, test=split_name)
            if model == "ts_lr":
                maj = np.full(len(y3t), -1)
                for tr, te in splits:
                    maj[te] = np.bincount(y3t[tr]).argmax()
                _record(rows, per_subject_accuracy(y3t, maj, task.subject), model="majority", test=split_name)
        rec_id = sub.subject * 2 + sub.condition
        rec_label = dict(zip(rec_id, y3))
        pred_rec = out_of_fold(f3, rec_id, random_splits(len(rec_id), cfg.n_folds_random, cfg.seed, rec_id), model, cfg.seed)
        oracle = np.array([rec_label[r] for r in pred_rec])
        _record(rows, per_subject_accuracy(y3, oracle, sub.subject), model=model, test="rating3_S2_identity_oracle")
        logger.info("E2 %s done", model)
    frame = pd.DataFrame(rows)
    for (model, test), grp in frame.groupby(["model", "test"]):
        summary[f"{model}/{test}"] = summarise(grp["score"], cfg.n_boot, cfg.seed)
    return summary, frame


def run_e3(ws: WindowSet, feats: Feats, cfg: ExperimentConfig) -> Result:
    """LOSO decoding of first vs second half of the same recording (drift)."""
    rows: List[Dict] = []
    half = ws.n_in_recording // 2
    odd_middle = (ws.n_in_recording % 2 == 1) & (ws.position == half)
    y_half = (ws.position >= half).astype(int)
    for cond, label in ((REST, "rest"), (TASK, "task")):
        sel = np.where((ws.condition == cond) & ~odd_middle)[0]
        sub = ws.subset(sel)
        for model in MODELS:
            f = feats[MODEL_INPUT[model]][sel]
            pred = out_of_fold(f, y_half[sel], list(loso_splits(sub.subject)), model, cfg.seed)
            _record(rows, per_subject_accuracy(y_half[sel], pred, sub.subject), model=model, test=f"half_{label}")
        logger.info("E3 %s done", label)
    frame = pd.DataFrame(rows)
    summary: Dict = {}
    pvals: Dict[str, float] = {}
    for (model, test), grp in frame.groupby(["model", "test"]):
        key = f"{model}/{test}"
        summary[key] = summarise(grp["score"], cfg.n_boot, cfg.seed)
        pvals[key] = wilcoxon_vs(grp["score"], 0.5, alternative="greater")
    summary["p_vs_chance_holm"] = holm(pvals)
    return summary, frame
