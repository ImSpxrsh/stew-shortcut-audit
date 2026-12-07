"""Paper figures (PDF) and LaTeX tables from one results directory.

Usage:
    uv run python run/pipeline/make_figures.py outputs/stew_YYYYMMDD_HHMMSS paper
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from stew_audit.stats import complete_pivot, summarise  # noqa: E402

logger = logging.getLogger(__name__)
FIG_W = 3.0  # inches; SCITEPRESS column is 7.5 cm, so figures print at true size
PALETTE: Sequence[str] = ("#257de0", "#f47230", "#00b894", "#f2a600")  # validated, light mode
MARKERS: Sequence[str] = ("o", "s", "^", "D")
MODEL_LABEL: Dict[str, str] = {"ts_lr": "TS-LR", "bp_lr": "BP-LR", "bp_hgb": "BP-HGB", "eegnet": "EEGNet"}
SPLIT_LABEL: Dict[str, str] = {
    "S1_random_overlap": "S1 random\n(overlap)", "S2_random": "S2 random",
    "S3_temporal": "S3 temporal", "S4_loso": "S4 LOSO",
}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "grid.color": "#e5e5e5", "grid.linewidth": 0.5,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def _load(result_dir: Path, exp: str) -> Dict:
    path = result_dir / f"{exp}_summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _err(stat: Dict) -> List[float]:
    return [stat["mean"] - stat["ci_lo"], stat["ci_hi"] - stat["mean"]]


def fig_e1(s: Dict, out: Path) -> None:
    """Grouped bars: accuracy per evaluation regime and model."""
    models = [m for m in MODEL_LABEL if f"{m}/S4_loso" in s]
    splits = list(SPLIT_LABEL)
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        xs = [j + (i - (len(models) - 1) / 2) * width for j in range(len(splits))]
        stats = [s[f"{m}/{sp}"] for sp in splits]
        ax.bar(xs, [st["mean"] for st in stats], width * 0.88, color=PALETTE[i], label=MODEL_LABEL[m],
               yerr=list(zip(*[_err(st) for st in stats])), error_kw={"elinewidth": 0.6, "capsize": 1.5})
    ax.axhline(0.5, color="#555555", lw=0.6, ls="--")
    ax.text(len(splits) - 0.5, 0.51, "chance", ha="right", va="bottom", fontsize=6, color="#555555")
    ax.set_xticks(range(len(splits)), [SPLIT_LABEL[sp] for sp in splits])
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Accuracy (rest vs task)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(models), fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(out / "fig_e1_protocols.pdf")
    plt.close(fig)


def fig_e4(s: Dict, out: Path) -> None:
    """Grouped bars: LOSO accuracy for ALL / ART / CORT feature sets."""
    models = [m for m in ("bp_lr", "bp_hgb") if f"{m}/ALL" in s]
    sets = ["ALL", "ART", "CORT"]
    names = {"ALL": "All (70)", "ART": "Artefact-prone", "CORT": "Cortical"}
    fig, ax = plt.subplots(figsize=(FIG_W, 1.8))
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        xs = [j + (i - (len(models) - 1) / 2) * width for j in range(len(sets))]
        stats = [s[f"{m}/{k}"] for k in sets]
        ax.bar(xs, [st["mean"] for st in stats], width * 0.88, color=PALETTE[i + 1], label=MODEL_LABEL[m],
               yerr=list(zip(*[_err(st) for st in stats])), error_kw={"elinewidth": 0.6, "capsize": 1.5})
    ax.axhline(0.5, color="#555555", lw=0.6, ls="--")
    ax.set_xticks(range(len(sets)), [names[k] for k in sets])
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("LOSO accuracy")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(out / "fig_e4_artefacts.pdf")
    plt.close(fig)


def fig_e5(frame: pd.DataFrame, out: Path, n_boot: int, seed: int) -> None:
    """Within-subject change in balanced accuracy relative to the balanced stream (p = 0.5)."""
    methods = {"N0": "N0 none", "N1": "N1 stream stats", "N3": "N3 rest calibration"}
    models = [m for m in ("ts_lr", "bp_lr") if m in set(frame.model)]
    props = sorted(frame.p_task.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(FIG_W, 2.2), sharey=True)
    axes = [axes] if len(models) == 1 else list(axes)
    for ax, m in zip(axes, models):
        for i, (key, label) in enumerate(methods.items()):
            piv = complete_pivot(frame[(frame.model == m) & (frame.method == key)], "p_task", f"{m}/{key}")
            if 0.5 not in piv.columns:
                raise ValueError("E5 frame has no p = 0.5 reference")
            stats = [summarise(piv[p] - piv[0.5], n_boot, seed) for p in props]
            ax.fill_between(props, [st["ci_lo"] for st in stats], [st["ci_hi"] for st in stats],
                            color=PALETTE[i], alpha=0.18, lw=0)
            ax.plot(props, [st["mean"] for st in stats], color=PALETTE[i], lw=1.5, marker=MARKERS[i], ms=3.5, label=label)
        ax.axhline(0, color="#555555", lw=0.6, ls="--")
        ax.set_title(MODEL_LABEL[m], fontsize=8)
        ax.set_xticks([props[0], 0.5, props[-1]])
        ax.set_xticks(props, minor=True)
        ax.yaxis.grid(True)
    axes[0].set_ylabel("$\\Delta$ balanced acc. vs $p=0.5$")
    fig.supxlabel("Task proportion $p$ in the test stream", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig_e5_normalisation.pdf")
    plt.close(fig)


def _cell(stat: Dict) -> str:
    return f"{stat['mean']:.3f} [{stat['ci_lo']:.2f}, {stat['ci_hi']:.2f}]"


def table_e1(s: Dict, out: Path) -> None:
    """LaTeX table: regime x model, mean [95% CI]."""
    models = [m for m in MODEL_LABEL if f"{m}/S4_loso" in s]
    lines = [r"\begin{tabular}{l" + "c" * len(models) + "}", r"\toprule",
             "Regime & " + " & ".join(MODEL_LABEL[m] for m in models) + r" \\", r"\midrule"]
    for sp, label in SPLIT_LABEL.items():
        lines.append(label.replace("\n", " ") + " & " + " & ".join(_cell(s[f"{m}/{sp}"]) for m in models) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_e1.tex").write_text("\n".join(lines) + "\n")


def table_e2(s: Dict, out: Path) -> None:
    """LaTeX table: identity and rating-shortcut results, grouped by test."""
    groups = [
        (f"Subject ID (48-way, chance {s['chance_subject_id']:.3f})", [
            ("Within rest", "id_within_rest"), ("Within task", "id_within_task"),
            ("Train rest, test task", "id_cross_rest_to_task"), ("Train task, test rest", "id_cross_task_to_rest")]),
        ("Rating, both recordings (3-class)", [
            ("S2 random", "rating3_S2_random"), ("S2 identity oracle", "rating3_S2_identity_oracle"),
            ("S4 LOSO", "rating3_S4_loso")]),
        ("Rating, task recordings only", [
            ("S2 random", "rating3_task_only_S2_random"), ("S4 LOSO", "rating3_task_only_S4_loso")]),
    ]
    baselines = {
        "Rating, both recordings (3-class)": [("Majority", "majority/rating3_S4_loso"),
                                              ("Condition-aware", "condition_majority/rating3_S4_loso")],
        "Rating, task recordings only": [("Majority", "majority/rating3_task_only_S4_loso")],
    }
    lines = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r"Test & TS-LR & BP-LR \\"]
    for title, rows in groups:
        lines += [r"\midrule", rf"\multicolumn{{3}}{{@{{}}l}}{{{title}}} \\"]
        for label, key in rows:
            lines.append(f"{label} & {_cell(s[f'ts_lr/{key}'])} & {_cell(s[f'bp_lr/{key}'])}" + r" \\")
        for label, key in baselines.get(title, []):
            lines.append(f"{label} & \\multicolumn{{2}}{{c}}{{{_cell(s[key])}}}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_e2.tex").write_text("\n".join(lines) + "\n")


def main(result_dir: Path, paper_dir: Path) -> None:
    """Write every figure and table whose experiment summary exists."""
    figs, tabs = paper_dir / "figures", paper_dir / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    e1, e2, e4, e5 = (_load(result_dir, e) for e in ("E1", "E2", "E4", "E5"))
    if e1:
        fig_e1(e1, figs)
        table_e1(e1, tabs)
    if e2:
        table_e2(e2, tabs)
    if e4:
        fig_e4(e4, figs)
    if (result_dir / "E5_per_subject.csv").exists():
        cfg = json.loads((result_dir / "meta.json").read_text())["config"]
        fig_e5(pd.read_csv(result_dir / "E5_per_subject.csv"), figs, cfg["n_boot"], cfg["seed"])
    logger.info("Figures -> %s, tables -> %s", figs, tabs)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
