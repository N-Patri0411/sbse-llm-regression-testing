# VP8 regression-test suite selection

This repository compares NSGA-II, random and greedy baselines, eight cached LLM-generated initial suites, a size-matched random control, and a preference-guided variant. It uses a binary VP8 suite representation and maximizes historical detection and feature-value-pair coverage while minimizing execution cost.

## Correction and verified findings

An index-versus-mask error affected the earlier selected-suite held-out metrics and IDs. The corrected runner, targeted tests, 2,340-run rerun, independent audit, and affected artifacts are described in [the correction note](report/HELDOUT_CORRECTION.md). The older local `results/llm8_full_study` records are superseded. All 2,340 corrected training hypervolumes reproduce the older records.

For the nine eligible training transitions, NSGA-II beats random and greedy on training hypervolume, and LLM8 beats both standard NSGA-II and size-matched random8, with global Holm correction. Held-out recall does not show a globally significant LLM8-versus-standard or LLM8-versus-matched difference. The preference changed 386 of 390 paired final suites. It yielded within-family significant held-out coverage differences on 9 transitions, recall differences on 0, and cost differences on 1; see the tables for direction. Results are retrospective, conditional on fixed cached LLM proposals, and do not establish end-to-end speedup. Worker batches ran concurrently, so measured wall times can be affected by contention.

## Submission files

- [Final report PDF](report/VP8_Final_Report.pdf) and [source](report/report_final.md)
- [Corrected presentation PPTX](report/VP8_SBSE_Corrected_Presentation.pptx) and [PDF preview](report/VP8_SBSE_Corrected_Presentation.pdf)
- [Presenter guide](report/presenter_guide.md) and [crash course PDF](report/VP8_SBSE_Presentation_Crash_Course.pdf)
- [Corrected raw-run archive and analysis](results/llm8_corrected_20261210/)
- [Data correction note](report/HELDOUT_CORRECTION.md)

The raw archive contains 2,340 JSON records under `runs/`. Extract it before analysis; the archive remains the committed copy and extraction will not overwrite differing local records.

## Setup

The exact pinned requirements were verified on **Python 3.14.2 on Windows**. They do not install on the tested Python 3.10 environment. Pytest is included for the complete test suite.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m pytest -q
```

The UTF-8 setting avoids Windows console encoding problems. `.env` is ignored; cached LLM runs require no API key. Never commit credentials.

## Restore and verify the corrected study

```powershell
.\.venv\Scripts\python.exe -m experiments.extract_corrected_runs
.\.venv\Scripts\python.exe -m experiments.verify_corrected_study results/llm8_corrected_20261210
.\.venv\Scripts\python.exe -m experiments.llm8_comparison --output results/llm8_corrected_20261210 --analyze-only
.\.venv\Scripts\python.exe -m experiments.verify_statistics results/llm8_corrected_20261210
.\.venv\Scripts\python.exe report/build_llm8_final.py
.\.venv\Scripts\python.exe report/build_report.py
```

Analysis and report builders overwrite the corresponding generated tables, figure, report source, and PDF. The extraction command checks existing records and refuses to overwrite different files. The slide builder uses the bundled Artifact Tool paths configured in `report/deck/build_llm8_deck.mjs` and writes a separate validated output in `report/deck/output/`; copy that output to the submission filename after inspection. It is tied to the configured Windows runtime and is not required to use the included PPTX.

## Live demonstrations

Run the corrected three-method comparison on one transition and one seed. `--overwrite` recomputes existing records in that output directory:

```powershell
.\.venv\Scripts\python.exe -m experiments.llm8_comparison --output results/live_demo --methods nsga2 llm8_nsga2 interactive_llm8_nsga2 --seeds 1 --budget 640 --max-transitions 1 --verbose --overwrite
```

This comparison uses an automated preference at evaluation 320. For an actual interactive review, show the representative historical-front candidates, select a priority and cost cap, and continue the search:

```powershell
.\.venv\Scripts\python.exe -m experiments.human_preference_demo --output results/live_demo/human.json
```

The human example is illustrative, not a human-subject experiment. The output JSON is overwritten if the same path is reused. Both commands use cached LLM suites.

## Reproduce and change experiments

```powershell
.\.venv\Scripts\python.exe -m experiments.llm8_comparison --output results/my_reproduction --seeds 30 --budget 640
```

Change `--seeds`, `--budget`, `--methods`, or `--only-targets v1.6.1__v1.7.0` for a smaller run. The seeds start at 201. Existing run records are skipped unless `--overwrite` is supplied, which replaces the selected runs. A fresh output directory avoids mixing configurations. The formal results use 13 chronological targets, six methods, 30 fixed search seeds, and 640 evaluations including initialization. LLM responses are fixed across runs, not regenerated 30 times.

The exploratory tuning grid is in `experiments/run_tuning.py` and `results/tuning/selection.json` (population sizes 10, 20, 40; mutation rates 0.0002, 0.0004, 0.0008). It used two pairs, three seeds, and 120 evaluations; its overlap with the study is a limitation.

Front comparisons use Mann-Whitney U for NSGA-II versus random/greedy and paired Wilcoxon for the specified paired NSGA variants. The held-out table follows the same distinction. Holm correction is applied by family and globally; A12 reports probability of a greater left value, with half credit for ties. See the corrected CSV tables for values and direction.
