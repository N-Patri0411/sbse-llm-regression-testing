# VP8 regression-test selection with NSGA-II

This repository selects a VP8 encoder test suite after a release. It compares random search, a coverage-greedy baseline, standard NSGA-II, LLM-seeded NSGA-II, a size-matched random control, and preference-guided LLM-seeded NSGA-II. Each suite is a binary choice over eligible configurations. Search maximizes historical regression detection and feature-value-pair coverage while minimizing measured execution cost.

**Submission status:** Ready for submission. See `report/SUBMISSION_VALIDATION.md` for the clean-clone, raw-data, statistical, and live API checks and their scope.

## Quick start

The pinned environment has been verified on **Python 3.14.2 on Windows**. The pinned versions did not install in the Python 3.10 environment tested earlier. Python 3.14 is the supported setup for the submitted environment.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m pytest -q
```

In a POSIX shell use `python3.14 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`, and `python -m pytest -q`. The Windows UTF-8 setting prevents console encoding errors. Run commands from the repository root. The commands below use `python`; on Windows either activate `.venv` with `.\.venv\Scripts\Activate.ps1` first or replace `python` with `.\.venv\Scripts\python.exe`.

**Run offline with the committed LLM responses:**

```sh
python -m vp8sbse study --seed-source cached --preference default --output results/my_cached_run --max-transitions 1 --seeds 1 --budget 640 --verbose
```

This is a small demonstration, not the 30-run statistical study. Cached mode needs no API key. The formal study used the balanced preference, eight cached suites plus 32 random suites, 30 search seeds per method and transition, and 640 evaluations per run.

## Configure the OpenAI API

Copy `.env.example` to `.env` in the repository root. On PowerShell:

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally:

```dotenv
OPENAI_API_KEY=put_your_key_here
OPENAI_MODEL=gpt-6-luna
# OPENAI_BASE_URL=https://your-compatible-endpoint/v1
```

`gpt-6-luna` is the default if `OPENAI_MODEL` is omitted. Set `OPENAI_MODEL` or pass `--model MODEL_ID` to use another model available to the account. `OPENAI_BASE_URL` is optional for an OpenAI-compatible endpoint. The OpenAI SDK reads these environment variables; variables already set in the shell take precedence over `.env`. Account access, model availability, network access and billing depend on the API provider. Live calls can incur charges; see [OpenAI API pricing](https://platform.openai.com/pricing/). Never put a real key in `.env.example`, source code, an issue, or a committed log. `.env` is ignored by Git.

The submission validation used `gpt-5.6-luna` with an account that had access to that model. This does not establish access to the default model for a different account; set `OPENAI_MODEL` to a model your provider makes available.

## 1. Translate engineer feedback before the search

```sh
python -m vp8sbse feedback --feedback "Balance configuration coverage and testing cost"
```

This sends the feedback to the configured model and asks it to select one **predefined profile**. It writes `results/runtime/preference.json`, atomically replacing the previous profile only after a valid response. A failed API call or invalid response leaves the previous preference intact. The feedback, prompt, response, selected profile and model identifier are saved locally; do not include secrets in the feedback. This command runs separately, before the search. The LLM does not alter the fitness equations.

| Profile | Recall | Severity | Coverage | Cost saving | Training cost target |
|---|---:|---:|---:|---:|---:|
| balanced (default) | 0 | 0 | 0.5 | 0.5 | 10% of full suite |
| detection | 0.5 | 0.5 | 0 | 0 | 10% of full suite |
| coverage | 0 | 0 | 1 | 0 | 10% of full suite |
| cost | 0 | 0 | 0 | 1 | 10% of full suite |

The model selects a profile name; it does not invent weights or change the target. Inspect the saved JSON to confirm the interpretation. Run the feedback command again to replace it. If no saved profile exists, the study runner uses the built-in **balanced** profile without an API call. To ignore any saved feedback and force the historical study profile, use `--preference default`. To use a specific saved profile file, use `--preference-file path/to/profile.json`. A missing explicit file is an error.

The profile influences the final training-front suite choice for all methods and, for `interactive_llm8_nsga2`, survivor preference after half the evaluation budget. The fixed cost target is not a guarantee that every final choice meets the target: if none on the front meets it, the cheapest suite is selected. A detection profile changes the selection priorities; it does not prove higher held-out recall.

## 2. Run with cached or live LLM suites

### Cached responses: offline and reproducible

```sh
python -m vp8sbse study --seed-source cached --preference default --output results/reproduction --seeds 30 --budget 640 --verbose
```

For each target transition, the runner reads `results/llm_population_study/llm_pools/<target>.json`. The study selects suite IDs 1, 6, 11, 16, 21, 26, 31 and 36, the first accepted proposal from each of eight historical prompt batches. These pools were produced with `gpt-5.6-luna`; the new default model does not alter them. They include the recorded prompts, responses and historical context, and exclude target outcomes. The same pool is reused across the 30 search seeds. Cached mode reproduces the initialization used in the submitted analysis and makes no LLM request.

### Live responses: requires an API key

```sh
python -m vp8sbse study --seed-source live --output results/my_live_run --max-transitions 1 --seeds 1 --budget 640 --verbose
```

For each selected target, the configured model receives the eligible configuration IDs, feature values, prior-transition runtimes and relative changes, plus release names. The later target measurements and regression labels are excluded from the prompt. The model returns eight candidate suites in one response. The code checks that the response contains exactly eight nonempty, distinct suites containing unique valid integer indices before search begins. It saves each validated prompt, response, requested and returned model, token usage when available, and suite IDs under `results/my_live_run/llm_inputs/`. An invalid response is saved as `*.invalid.json` and reported as an error; an API failure stops the run. There is no silent switch to random suites or cached responses. Review the prompt and data-sharing policy before using another provider.

A live pool already present in the output directory is reused unless `--overwrite` is supplied. `--overwrite` requests a fresh pool and replaces selected run records; use a new output directory to preserve earlier runs. Live generation uses one eight-suite response per target, while the submitted cached study selected one suite from each of eight separate batches. The workflows are therefore comparable in interface, but a fresh live run is not an exact reproduction of the published cached experiment. Search seeds vary optimizer randomness, not LLM response randomness; repeat live generation in separate output folders to study model variability.

### Common controls

| Option | Meaning | Default |
|---|---|---|
| `--seed-source cached` / `live` | Use archived pools or request new suites | cached |
| `--preference saved` / `default` | Use latest translated profile if present or force balanced | saved |
| `--preference-file FILE` | Use one explicit translated preference JSON | local latest or balanced |
| `--only-targets v1.6.1__v1.7.0` | Restrict target transitions | all 13 |
| `--max-transitions N` | Run the first N chronological targets | all |
| `--methods METHOD ...` | Choose one or more methods listed below | all six |
| `--seeds N` | Number of search seeds, numbered 201 onward | 30 |
| `--budget N` | Fitness evaluations per run, including initialization | 640 |
| `--population N` | NSGA-II population size; at least 8 | 40 |
| `--mutation-rate P` | Per-bit mutation probability in [0, 1] | 0.0004 |
| `--threshold P` | Relative slowdown required for a regression | 0.05 |
| `--model MODEL_ID` | Override the live LLM model | `.env` or gpt-6-luna |
| `--verbose` | Print progress every population-sized batch | off |
| `--overwrite` | Replace selected records and, in live mode, regenerate pools | off |
| `--analyze-only` | Recompute tables from existing records, without running search | off |

Method names: `random_search`, `coverage_greedy`, `nsga2`, `llm8_nsga2`, `interactive_llm8_nsga2`, `matched_random8_nsga2`. The preference-guided method needs a budget of at least twice the population size so the halfway review occurs after initialization. All methods within a comparison must use the same budget, eligible configurations and thresholds. `--threshold` changes evaluation labels; archived LLM suggestions still reflect the historical context and threshold at which they were generated. `--only-targets` expects adjacent target transition IDs, not individual release names.

Existing run files are skipped only when their recorded source, preference, pool hash, budget, population, mutation and threshold match the requested settings. Otherwise the runner stops; use a new folder or explicitly pass `--overwrite`. Rerunning with `--overwrite` replaces data in that folder. Set `--preference default` for formal reproduction even if you previously saved another preference.

## 3. Inspect logs and results

The study runner prints evaluations, training-front size and training hypervolume with `--verbose`. After each run it prints held-out R (recall), Q (feature-pair coverage), C (target runtime fraction), and local search time. Target R/Q/C are calculated for the selected suite after selection, not used as future labels during the search. Training HV is a multi-objective front metric, not recall or an accuracy percentage. R is undefined when the target has no qualifying regressions.

Each output folder contains:

| Path | Contents |
|---|---|
| `runs/<target>_<method>_s<seed>.json` | One raw run: seed, budget, historical metrics, convergence history, selected IDs, held-out scores, preference and pool metadata. |
| `design.json`, `run_manifest.json` | Experiment configuration and recorded run counts. |
| `summary_long.csv`, `llm_wins_table.csv` | Per-transition medians and method comparisons. |
| `front_quality_summary.csv`, `front_quality_tests.csv` | Training-front hypervolume summaries and significance/effect results. |
| `paired_tests.csv` | Held-out recall, severity, coverage and cost comparisons. |
| `llm_inputs/` | Validated live prompts and responses, when live mode is used. |

Generated folders under `results/` are ignored by Git except the explicitly retained submission evidence. Output may contain engineer feedback or prompts; inspect before sharing. The default saved preference and live output are local and are not committed automatically.

For example, after the offline quick start, inspect `results/my_cached_run/runs/` for JSON logs and `results/my_cached_run/summary_long.csv` for summaries. The final convergence chart is `report/figures/llm8_convergence.png`, and the report and presentation PDFs are in `report/`. Open these files using your normal file browser or image/PDF viewer.

## Reproduce the corrected final results

The submitted historical study contains 2,340 raw JSON records: 13 target transitions x 6 methods x 30 search seeds. To keep the checkout small they are stored unmodified in `results/llm8_corrected_20261210/raw_runs.zip`. Extract and verify:

```sh
python -m experiments.extract_corrected_runs
python -m experiments.verify_corrected_study results/llm8_corrected_20261210
python -m vp8sbse study --output results/llm8_corrected_20261210 --analyze-only
python -m experiments.verify_statistics results/llm8_corrected_20261210
python report/build_llm8_final.py
python report/build_report.py
```

Extraction checks existing files and refuses to overwrite a differing record. Analysis overwrites the generated CSV tables and manifest. The report builders regenerate the earlier report source, figure and PDF; they overwrite the submitted final PDF, which was supplied separately. Preserve a copy of `report/VP8_Final_Report.pdf` before running the report builders. The verification script checks all expected targets, seeds, evaluation counts, LLM cache metadata and selected-suite held-out calculations. The statistics verifier recomputes 54 training-front and 220 held-out tests, A12 and Holm corrections from raw records. `--legacy results/llm8_full_study` additionally compares training hypervolume against the old local records if those records exist.

To reproduce searches rather than just analysis, use a fresh folder and the exact balanced cached configuration:

```sh
python -m vp8sbse study --seed-source cached --preference default --output results/full_reproduction --seeds 30 --budget 640 --population 40 --mutation-rate 0.0004 --threshold 0.05
```

A full run executes 2,340 searches and may take several minutes. The random seeds and fixed cached responses make search results reproducible; wall-clock times vary by machine. Formal result timings also reflect concurrent worker batches and exclude LLM generation time.

## Live human review

```sh
python -m experiments.human_preference_demo --output results/live_demo/human.json
```

This separate demonstration uses cached suites, prints representative historical Pareto candidates at evaluation 320, asks a person for a priority and cost cap, then continues to 640 evaluations. The JSON output is overwritten if its path exists. It is one illustrative human interaction, not a human-subject study and not the automated profile experiment. For automated comparison with progress, use the quick-start command; append `--overwrite` only if its output should be replaced.

## Research design and interpretation

The VP8 source has 15 releases and 14 adjacent transitions. The first transition supplies historical context, leaving 13 next-transition targets. Configurations affected by the documented `rtQuality=1` and `twoPass=1` discrepancy are excluded consistently; 2,256 configurations remain. Each solution is a nonempty binary vector over those configurations, giving 2^2256 - 1 possible suites.

A configuration qualifies as a regression when `(new runtime / old runtime) - 1 > 0.05`. Detection D is the mean of regression recall and severity-weighted recall. Q is the fraction of observed eligible pairs of feature values represented by the suite. C is the sum of selected later-release runtimes. NSGA-II maximizes D and Q and minimizes C using non-dominated rank, crowding distance, tournament selection, uniform crossover, bit-flip mutation and elitist survival. When no regressions exist, recall is undefined and coverage and cost drive that transition. During the retrospective evaluation the search uses the immediately previous transition, then a suite selected on that historical front is evaluated against the later target.

The exploratory tuning grid in `experiments/run_tuning.py` used population sizes 10, 20 and 40 and mutation rates 0.0002, 0.0004 and 0.0008, on two training pairs, three seeds and 120 evaluations. `results/tuning/selection.json` records the selected population of 40 and mutation rate of 0.0004. The original tuning raw records and batch manifests are retained in `results/tuning_evidence.tar.gz`; the script and nine `experiments/tune_*.json` files specify the configurations. Tuning includes a pair used in the broader study, which is a limitation.

Post-demo checks: `python -m experiments.coverage_plateau_check` reproduces the random-suite coverage diagnostic. `results/budget_feedback_pilot/` contains nine exploratory 3,000-evaluation runs (three methods, three seeds, one target), their configuration and automatically generated outputs. They do not replace the formal 30-run results and their small-sample significance tables must not be treated as confirmatory evidence. Reproduce in a fresh output folder with `python -m experiments.llm8_comparison --output results/budget_feedback_reproduction --only-targets v1.6.1__v1.7.0 --methods nsga2 llm8_nsga2 coverage_greedy --seeds 3 --budget 3000 --preference default`.

Hypervolume uses reference 1.01 in each normalized objective, so three-dimensional HV can be as high as 1.030301. The formal HV tests compare only the nine three-objective historical transitions. Historical raw records for the other four transitions used a dummy detection dimension, scaling their displayed volumes by 0.01; they were excluded from the front tests. New searches log `HV2D` as coverage/cost area for those transitions and `HV3D` otherwise. These different-dimensional values must not be compared or pooled. Each log identifies both the training and target transition.

The front comparisons use Mann-Whitney U for NSGA-II against random and greedy, and paired Wilcoxon for the relevant seeded comparisons. The held-out table uses the same distinction. Holm correction is reported within each comparison/metric family and across the 54 front or 220 held-out tests. Vargha-Delaney A12 estimates the probability that a left-method value exceeds a right-method value, giving ties half credit; lower cost is better, so interpret direction accordingly. A two-sided significant difference does not automatically favor the method on the left.

## Verified findings and limitations

- Standard NSGA-II exceeded random and greedy on training-front hypervolume across nine eligible three-objective transitions, after global Holm correction.
- LLM8 exceeded standard NSGA-II and the size-matched random8 control on training-front hypervolume across those nine transitions, after global correction. All 2,340 corrected training HV values matched the previous records.
- Held-out recall was generally low and mixed. No LLM8-versus-standard or LLM8-versus-matched recall comparison survived the broad global correction across 220 held-out tests.
- The balanced preference changed 386/390 paired final suite choices. Within-family adjusted differences occurred on 0 recall, 9 coverage and 1 cost transitions; consult `paired_tests.csv` for direction and global correction.
- The historical LLM pools are fixed. Thirty search seeds are not 30 independent LLM responses. The automated preference proxy is not a human-subject study. The newly added live and natural-language workflows have not been evaluated in the formal matrix.
- Runtime cost is a measured proxy, pair coverage is not fault coverage, and the later-transition measurements are retrospective. A better training Pareto front does not guarantee future regression recall or an end-to-end speedup.

An earlier selected-suite index-versus-mask bug invalidated the old held-out results and preference-change count. It was corrected and the entire study rerun. See `report/HELDOUT_CORRECTION.md`; use only the corrected raw archive and tables. Superseded exploratory runs and scripts were removed from the current submission tree but remain in repository history and, where present, in the original local workspace.

## Submission map

```text
.env.example                         API setup template (no key)
vp8sbse/                             data, fitness, NSGA-II, LLM and preferences
experiments/llm8_comparison.py       main cached/live study and statistics
experiments/human_preference_demo.py  live midpoint human review
experiments/verify_*.py              run and statistical audits
experiments/run_tuning.py            tuning workflow
results/llm_population_study/        13 historical LLM pools
results/llm8_corrected_20261210/     final raw archive, CSVs, manifest, audit
results/tuning_evidence.tar.gz       archived tuning raw logs and manifests
data/VP8/                            dataset, feature model and provenance
report/VP8_Final_Report.pdf          submitted final report (7 pages)
report/VP8_SBSE_Corrected_Presentation.pptx  final slides (12 pages)
tests/                               regression and workflow tests
```

The included final PowerPoint and PDF can be opened directly. The scripts under `report/deck/` reproduce earlier presentation designs and do not regenerate the final edited deck. The full Git history includes older experimental outputs; use `git clone --depth 1 <repository-url>` for a smaller submission checkout without rewriting project history.

See [the grading-criteria checklist](report/SUBMISSION_CHECKLIST.md) for the location of each required item and its remaining limitations.
