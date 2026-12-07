"""Print a compact table of every *_summary.json in a results directory.

Usage:
    uv run python run/pipeline/report.py outputs/stew_YYYYMMDD_HHMMSS
"""

import json
import sys
from pathlib import Path
from typing import Dict


def _fmt(key: str, val: object) -> str:
    if isinstance(val, dict) and "mean" in val:
        return f"  {key:<45} {val['mean']:.3f} [{val['ci_lo']:.3f}, {val['ci_hi']:.3f}] n={val['n']}"
    if isinstance(val, dict):
        inner = ", ".join(f"{k}={v:.2g}" for k, v in val.items())
        return f"  {key:<45} {inner}"
    if isinstance(val, float):
        return f"  {key:<45} {val:.4g}"
    return f"  {key:<45} {val}"


def main(result_dir: Path) -> None:
    """Print each experiment summary in file order."""
    for path in sorted(result_dir.glob("E*_summary.json")):
        summary: Dict = json.loads(path.read_text())
        sys.stdout.write(f"\n== {path.stem}\n")
        for key, val in summary.items():
            sys.stdout.write(_fmt(key, val) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
