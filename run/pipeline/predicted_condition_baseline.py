"""Exploratory D14: rating baseline that uses a *predicted* condition instead of the true one.

For each LOSO fold over the 45 rated subjects, a rest/task classifier (same model and features
as the rating classifier) predicts each test window's condition; the window then receives the
majority rating class of that condition among the training recordings. This removes the
condition oracle from the E2 condition-aware baseline.

Usage:
    uv run python run/pipeline/predicted_condition_baseline.py data/STEW <E2-E5 result dir>
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from stew_audit import ExperimentConfig, FeatureFactory, build_windows
from stew_audit.config import REST, TASK
from stew_audit.evaluate import loso_splits, out_of_fold, per_subject_accuracy
from stew_audit.exp_identity import _rating_class
from stew_audit.models import MODEL_INPUT
from stew_audit.stats import holm, summarise, wilcoxon_paired

logger = logging.getLogger(__name__)
MODELS = ("ts_lr", "bp_lr")


def cascade(cond_pred: np.ndarray, cond_true: np.ndarray, y3: np.ndarray, splits: List) -> np.ndarray:
    """Map each test window's predicted condition to the training majority rating for that condition."""
    out = np.full(len(y3), -1, dtype=int)
    for tr, te in splits:
        maj = {c: np.bincount(y3[tr][cond_true[tr] == c]).argmax() for c in (REST, TASK)}
        out[te] = [maj[c] for c in cond_pred[te]]
    return out


def main(data_dir: Path, result_dir: Path) -> None:
    """Run the cascade baseline and compare it with the saved E2 LOSO rating results."""
    meta = json.loads((result_dir / "meta.json").read_text())
    cfg = ExperimentConfig()
    if (meta["config"]["seed"], meta["config"]["n_boot"]) != (cfg.seed, cfg.n_boot):
        raise ValueError("Config differs from the confirmatory run")
    ws, digest = build_windows(data_dir, cfg.preproc, cfg.window)
    if digest != meta["dataset_hash"]:
        raise ValueError(f"Dataset hash {digest} != {meta['dataset_hash']}")
    sub = ws.subset(np.where(ws.rating > 0)[0])
    y3 = _rating_class(sub.rating, cfg.rating_bins)
    splits = list(loso_splits(sub.subject))
    feats = {name: FeatureFactory(name)(sub.X) for name in ("bp", "cov")}
    e2 = pd.read_csv(result_dir / "E2_per_subject.csv")
    e2 = e2[e2.test == "rating3_S4_loso"]
    oracle = e2[e2.model == "condition_majority"].set_index("subject")["score"]

    rows: List[Dict] = []
    summary: Dict = {}
    pvals: Dict[str, float] = {}
    for model in MODELS:
        cond_pred = out_of_fold(feats[MODEL_INPUT[model]], sub.condition, splits, model, cfg.seed)
        rating_pred = cascade(cond_pred, sub.condition, y3, splits)
        cond_acc = per_subject_accuracy(sub.condition, cond_pred, sub.subject)
        casc_acc = per_subject_accuracy(y3, rating_pred, sub.subject)
        direct = e2[e2.model == model].set_index("subject")["score"]
        if set(direct.index) != set(casc_acc.index):
            raise ValueError("E2 and cascade cover different subjects")
        for subj in casc_acc.index:
            rows.append({"model": model, "subject": int(subj), "cascade": casc_acc[subj],
                         "rest_task": cond_acc[subj], "direct": direct[subj], "oracle": oracle[subj]})
        summary[f"{model}/rest_task_acc"] = summarise(cond_acc, cfg.n_boot, cfg.seed)
        summary[f"{model}/cascade"] = summarise(casc_acc, cfg.n_boot, cfg.seed)
        summary[f"{model}/cascade-direct"] = summarise(casc_acc - direct.loc[casc_acc.index], cfg.n_boot, cfg.seed)
        pvals[f"{model}/cascade_vs_direct"] = wilcoxon_paired(casc_acc, direct.loc[casc_acc.index])
        pvals[f"{model}/cascade_vs_oracle"] = wilcoxon_paired(casc_acc, oracle.loc[casc_acc.index])
    summary["p_holm"] = holm(pvals)
    summary["dataset_hash"] = digest
    (result_dir / "D14_predicted_condition_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(rows).to_csv(result_dir / "D14_predicted_condition_per_subject.csv", index=False)
    for model in MODELS:
        c, d = summary[f"{model}/cascade"], summary[f"{model}/cascade-direct"]
        logger.info("%s rest/task %.3f | cascade %.3f [%.3f, %.3f] | cascade-direct %+.3f [%+.3f, %+.3f] p_holm=%.2g",
                    model, summary[f"{model}/rest_task_acc"]["mean"], c["mean"], c["ci_lo"], c["ci_hi"],
                    d["mean"], d["ci_lo"], d["ci_hi"], summary["p_holm"][f"{model}/cascade_vs_direct"])
    logger.info("p_holm: %s", summary["p_holm"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
