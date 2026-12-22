# Rest, Identity, or Artefact? Auditing What EEG Workload Classifiers Learn on STEW

Larry Zhang (Bellevue College) · Revanth Kambhampati (Coppell High School) · Sparsh Roy (Hopewell Valley Central High School; Department of Medicine, University of California, San Francisco, San Francisco, CA, USA) · Ameer Abdulla (Independent Researcher) · Bryan Bu (Department of Mathematics and Statistics, University of Massachusetts at Amherst, Amherst, MA, USA)

All authors contributed equally and share first authorship.

**Project page:** https://imspxrsh.github.io/stew-shortcut-audit/ · **Paper:** [`paper/main.pdf`](paper/main.pdf)

Accuracies reported on [STEW](https://doi.org/10.1109/TNSRE.2018.2872924), a popular EEG workload dataset, range from chance to above 0.99. This repo contains a pre-specified audit of what classifiers actually learn there:

- **Evaluation:** Moving from random window splits to leave-one-subject-out costs 6–17 points (shallow models reach 0.75–0.78).
- **Identity:** A single 2-s window identifies its subject out of 48 with up to 0.96 accuracy. Under LOSO, 3-level rating classifiers do worse than a rule that only knows rest vs. task.
- **Artefacts:** Artefact-prone features (lateral delta/gamma plus ocular proxies) keep 79–94% of the above-chance accuracy. Nested selection picks F8 + O2 in 48/48 folds.
- **Normalisation:** Normalising with the test stream's own statistics exploits STEW's exact 50/50 class balance. At 10% or 90% task, balanced accuracy drops 5–6 points, while a 30-s rest calibration is unaffected.

## Setup

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest            # smoke tests on synthetic STEW-format data
```

Download STEW and put the `subNN_lo.txt` / `subNN_hi.txt` files and `ratings.txt` under `data/STEW/` (the `data/` folder is git-ignored).

## Running the experiments

```bash
uv run python run/pipeline/run_experiments.py --data-dir data/STEW --exp E1 E2 E3 E4 E5
uv run python run/pipeline/run_experiments.py --data-dir data/STEW --exp E6 E6b
uv run python run/pipeline/make_figures.py
```

Each run writes `outputs/<tag>_<timestamp>/` with per-subject CSVs, JSON summaries (mean, 95% bootstrap CI, Holm-corrected p-values), the config, the environment and a dataset hash.

| Exp. | Question | Code |
|---|---|---|
| E1 | Rest vs. task under four split protocols (random overlap → LOSO) | `exp_identity.run_e1` |
| E2 | Subject ID, 3-level rating task, identity oracle, baselines | `exp_identity.run_e2` |
| E3 | First vs. second half of a recording (drift) | `exp_identity.run_e3` |
| E4 | All vs. artefact-prone vs. cortical band-power features | `exp_shortcut.run_e4` |
| E5 | Per-subject normalisation under shifted class balance | `exp_shortcut.run_e5` |
| E6 | Single-channel map, nested greedy channel selection | `exp_channels.run_e6` |

## Layout

```
src/stew_audit/   package: data loading, features, models, splits, stats, experiments
run/pipeline/     entry points: experiments, figures/tables, exploratory analyses
tests/            smoke tests on synthetic data
paper/            LaTeX source, figures and tables
docs/             project website (GitHub Pages)
```
