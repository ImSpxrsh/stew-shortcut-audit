"""Exploratory (not pre-registered) contrasts on saved per-subject results.

Usage:
    uv run python run/pipeline/exploratory.py <E2-E5 result dir> [<E6 result dir>]

Writes exploratory_summary.json into the first directory (protocol deviations D10, D13).
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from stew_audit.stats import complete_pivot, holm, summarise, wilcoxon_paired

logger = logging.getLogger(__name__)


def _settings(result_dir: Path) -> Dict:
    """Bootstrap settings and dataset hash recorded with a confirmatory run."""
    meta = json.loads((result_dir / "meta.json").read_text())
    return {"n_boot": meta["config"]["n_boot"], "seed": meta["config"]["seed"], "hash": meta["dataset_hash"]}


def e5_vs_n0(frame: pd.DataFrame, n_boot: int, seed: int) -> Dict:
    """Paired differences N1 - N0 and N3 - N0 per model and task proportion, Holm over all."""
    out: Dict = {}
    pvals: Dict[str, float] = {}
    for model, grp in frame.groupby("model"):
        for p, g in grp.groupby("p_task"):
            piv = complete_pivot(g, "method", f"{model}/p={p}")
            for other in ("N1", "N3"):
                key = f"{model}/p={p}/{other}-N0"
                out[key] = summarise(piv[other] - piv["N0"], n_boot, seed)
                pvals[key] = wilcoxon_paired(piv[other], piv["N0"])
    out["p_holm"] = holm(pvals)
    return out


def e6_pair_vs_all(e4: pd.DataFrame, e6: pd.DataFrame, n_boot: int, seed: int) -> Dict:
    """Paired difference: nested greedy channel set minus all 70 band-power features (BP-LR)."""
    allf = e4[(e4.model == "bp_lr") & (e4.set == "ALL")].set_index("subject")["score"]
    pair = e6[e6.part == "greedy"].set_index("subject")["score"]
    if set(allf.index) != set(pair.index):
        raise ValueError("E4 and E6 cover different subjects")
    diff = pair - allf.loc[pair.index]
    return {"greedy-ALL": summarise(diff, n_boot, seed), "p": wilcoxon_paired(pair, allf.loc[pair.index])}


def main(e25_dir: Path, e6_dir: Optional[Path]) -> None:
    """Compute the exploratory contrasts and write them next to the E2-E5 results."""
    st = _settings(e25_dir)
    summary: Dict = {"E5_vs_N0": e5_vs_n0(pd.read_csv(e25_dir / "E5_per_subject.csv"), st["n_boot"], st["seed"])}
    if e6_dir is not None:
        if _settings(e6_dir)["hash"] != st["hash"]:
            raise ValueError("E6 and E2-E5 runs used different data")
        summary["E6_pair_vs_all"] = e6_pair_vs_all(pd.read_csv(e25_dir / "E4_per_subject.csv"),
                                                   pd.read_csv(e6_dir / "E6_per_subject.csv"), st["n_boot"], st["seed"])
    (e25_dir / "exploratory_summary.json").write_text(json.dumps(summary, indent=2))
    e5 = summary["E5_vs_N0"]
    for key, val in e5.items():
        if key != "p_holm":
            logger.info("%-28s %+.3f [%+.3f, %+.3f]  p_holm=%.2g", key, val["mean"], val["ci_lo"], val["ci_hi"],
                        e5["p_holm"][key])
    if "E6_pair_vs_all" in summary:
        d = summary["E6_pair_vs_all"]
        g = d["greedy-ALL"]
        logger.info("E6 greedy - ALL: %+.3f [%+.3f, %+.3f] p=%.2g n=%d",
                    g["mean"], g["ci_lo"], g["ci_hi"], d["p"], g["n"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
