"""Exploratory follow-up to E4: cross channel group x band group (2x2), LOSO rest vs task.

Separates electrode location (lateral frontal/temporal vs cortical) from frequency band
(delta+gamma vs theta+alpha), which the pre-specified E4 subsets confound. No EOG proxies.

Usage:
    uv run python run/pipeline/exploratory_location_band.py --data-dir data/STEW
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from stew_audit import ExperimentConfig, FeatureFactory, build_windows
from stew_audit.evaluate import loso_splits, out_of_fold, per_subject_accuracy
from stew_audit.features import select_bp
from stew_audit.stats import complete_pivot, holm, summarise, wilcoxon_paired


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    cfg = ExperimentConfig()
    ws, _ = build_windows(args.data_dir, cfg.preproc, cfg.window)
    bp = FeatureFactory("bp")(ws.X)
    sub = cfg.subsets
    cells = {
        "lateral_dg": (sub.art_channels, sub.art_bands),
        "lateral_ta": (sub.art_channels, sub.cort_bands),
        "cortical_dg": (sub.cort_channels, sub.art_bands),
        "cortical_ta": (sub.cort_channels, sub.cort_bands),
    }
    splits = list(loso_splits(ws.subject))
    rows = []
    for model in ("bp_lr", "bp_hgb"):
        for name, (chans, bands) in cells.items():
            x, _ = select_bp(bp, chans, bands)
            pred = out_of_fold(x, ws.condition, splits, model, cfg.seed)
            for s, v in per_subject_accuracy(ws.condition, pred, ws.subject).items():
                rows.append({"model": model, "cell": name, "subject": int(s), "score": float(v)})
    frame = pd.DataFrame(rows)
    summary, pvals = {}, {}
    for model in ("bp_lr", "bp_hgb"):
        piv = complete_pivot(frame[frame.model == model], "cell", f"location x band {model}")
        for name in cells:
            summary[f"{model}/{name}"] = summarise(piv[name], cfg.n_boot, cfg.seed)
        loc = (piv.lateral_dg + piv.lateral_ta) / 2 - (piv.cortical_dg + piv.cortical_ta) / 2
        band = (piv.lateral_dg + piv.cortical_dg) / 2 - (piv.lateral_ta + piv.cortical_ta) / 2
        summary[f"{model}/location_effect"] = summarise(loc, cfg.n_boot, cfg.seed)
        summary[f"{model}/band_effect"] = summarise(band, cfg.n_boot, cfg.seed)
        pvals[f"{model}/location"] = wilcoxon_paired(loc, 0 * loc)
        pvals[f"{model}/band"] = wilcoxon_paired(band, 0 * band)
    summary["p_holm"] = holm(pvals)
    out = args.out_root / f"stew_explo_locband_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    frame.to_csv(out / "per_subject.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
