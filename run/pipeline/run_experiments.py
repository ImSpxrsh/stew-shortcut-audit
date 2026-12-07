"""Run the STEW shortcut-audit experiments and save results.

Usage:
    uv run python run/pipeline/run_experiments.py --data-dir data/STEW --exp E1 E2 E3 E4 E5
"""

import argparse
import dataclasses
import json
import logging
import os
import platform
import random
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import sklearn
import torch

from stew_audit import (
    ExperimentConfig, FeatureFactory, WindowConfig, build_windows,
    run_e1, run_e2, run_e3, run_e4, run_e5,
)
from stew_audit.exp_channels import run_e6, run_e6_bands

logger = logging.getLogger("run_experiments")


def set_seed(seed: int) -> None:
    """Seed every RNG in use."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def environment() -> Dict[str, str]:
    """Versions needed to reproduce the run."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "torch_device": "mps" if torch.backends.mps.is_available() else "cpu",
    }


def featurise(ws) -> Dict[str, np.ndarray]:
    """Compute every registered feature for a window set."""
    return {name: FeatureFactory(name)(ws.X) for name in ("bp", "cov", "raw")}


def main(argv: List[str] | None = None) -> None:
    """Parse arguments, build windows once, run the selected experiments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("outputs"))
    parser.add_argument("--exp", nargs="+", default=["E1", "E2", "E3", "E4", "E5"],
                        choices=["E1", "E2", "E3", "E4", "E5", "E6", "E6b"])
    parser.add_argument("--tag", default="stew")
    parser.add_argument("--n-boot", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = ExperimentConfig() if args.n_boot is None else ExperimentConfig(n_boot=args.n_boot)
    set_seed(cfg.seed)
    out = args.out_root / f"{args.tag}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(out / "main.log"), logging.StreamHandler()],
    )
    ws, digest = build_windows(args.data_dir, cfg.preproc, cfg.window)
    logger.info("Windows: %d, subjects: %d, dataset hash %s", len(ws), len(np.unique(ws.subject)), digest)
    feats = featurise(ws)
    meta = {"config": dataclasses.asdict(cfg), "env": environment(), "dataset_hash": digest,
            "n_windows": len(ws), "n_subjects": int(len(np.unique(ws.subject))), "experiments": args.exp}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    freeze = subprocess.run(["uv", "pip", "freeze"], capture_output=True, text=True, check=False)
    (out / "requirements.txt").write_text(freeze.stdout)

    runners = {
        "E2": lambda: run_e2(ws, feats, cfg),
        "E3": lambda: run_e3(ws, feats, cfg),
        "E4": lambda: run_e4(ws, feats, cfg),
        "E5": lambda: run_e5(ws, feats, cfg),
        "E6": lambda: run_e6(ws, feats, cfg),
        "E6b": lambda: run_e6_bands(ws, feats, cfg),
    }
    for exp in args.exp:
        if exp == "E1":
            ov_cfg = WindowConfig(length=cfg.window.length, step=cfg.window.length // 2)
            ws_ov, _ = build_windows(args.data_dir, cfg.preproc, ov_cfg)
            summary, frame = run_e1(ws, ws_ov, feats, featurise(ws_ov), cfg)
        else:
            summary, frame = runners[exp]()
        (out / f"{exp}_summary.json").write_text(json.dumps(summary, indent=2))
        frame.to_csv(out / f"{exp}_per_subject.csv", index=False)
        logger.info("%s finished -> %s", exp, out)
    logger.info("All done: %s", out)


if __name__ == "__main__":
    main()
