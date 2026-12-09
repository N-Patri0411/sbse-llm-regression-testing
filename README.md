# VP8 SBSE: selecting configurations to retest

This project uses search-based software engineering (SBSE) to choose a VP8 encoder test suite after a release. The study first evaluates standard NSGA-II against random search and coverage-greedy search, then tests whether cached LLM-generated starting suites improve NSGA-II's search front. It also includes a fixed preference-guided arm and a suite-size-matched random control.

## Final submission

| Deliverable | File |
|---|---|
| Final report (7 pages) | [report/VP8_Final_Report.pdf](report/VP8_Final_Report.pdf), source [report/report_final.md](report/report_final.md) |
| Main presentation (10 slides) | [report/VP8_SBSE_Final_Presentation.pptx](report/VP8_SBSE_Final_Presentation.pptx), with a [PDF preview](report/VP8_SBSE_Final_Presentation.pdf) |
| Study interpretation | [report/llm8_full_study/RESULTS.md](report/llm8_full_study/RESULTS.md) |
| Presenter guide | [report/presenter_guide.md](report/presenter_guide.md) |
| Raw runs and analysis | [results/llm8_full_study/](results/llm8_full_study/) |

The presentation tells one story: formulate and run NSGA-II first; compare its baselines; then explain LLM seeding, the matched-size control, held-out results and midpoint preference.

## Study design

- 13 chronological target transitions, 30 stochastic seeds per method and 640 objective evaluations per run (initial population included): 2,340 runs total.
- Six methods: random search, coverage-greedy, standard NSGA-II, LLM8+NSGA-II, preference-guided LLM8+NSGA-II, and size-matched random8+NSGA-II.
- Each 40-suite LLM population starts with 8 cached Luna proposals and 32 random suites. The matched control replaces those 8 with random suites of the same cardinalities, drawn from the full eligible configuration universe.
- Prompts see the full 2,256-configuration universe and permitted prior-transition data, but not outcomes from the held-out target transition. Eight cached responses are fixed across the 30 search seeds; these runs measure optimizer randomness, not LLM response variability.
- The interactive arm applies a balanced coverage/cost preference at evaluation 320 with a 10% training-cost cap. It changes selection pressure, not the fitness objectives, and is an automated preference proxy rather than a human-subject study.

## Main findings

- Standard NSGA-II beats random search and coverage-greedy on training-front hypervolume on all 9 eligible three-objective transitions after Holm correction.
- LLM8+NSGA-II improves training-front quality over both standard NSGA-II and the full-universe size-matched random control on all 9 eligible transitions, including the global Holm check across 54 front tests. Median A12 is about 1.00 for both comparisons.
- Held-out regression recall is transition-specific. Across 220 held-out tests, no LLM8-versus-standard recall comparison and one LLM8-versus-matched-random recall comparison survive global Holm correction.
- Every formal search uses 640 evaluations. The LLM-seeded searches did not show fewer iterations or faster total processing; cached response generation and network time are excluded from the search-time measurements.
- Midpoint preference selected a different final suite in 349 of 390 paired runs, but did not produce a robust held-out recall gain over the LLM8 arm.

These results support a bounded claim: on this cached retrospective VP8 dataset, LLM seeding improves the **training Pareto front** beyond both ordinary and size-matched random initialization. It does not establish a general held-out accuracy or processing-time advantage.

## Setup and commands

Python 3.11 or newer. Install dependencies in a virtual environment:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Recreate tables and charts from committed raw data, then rebuild the report:

```sh
python -m experiments.llm8_comparison --output results/llm8_full_study --analyze-only
python report/build_llm8_final.py
python report/build_report.py
```

Rerun the 30-seed study into a separate output folder:

```sh
python -m experiments.llm8_comparison --output results/llm8_reproduction --seeds 30 --budget 640
```

For a one-transition live demonstration:

```sh
python -m experiments.llm8_comparison --output results/live_demo --methods nsga2 llm8_nsga2 interactive_llm8_nsga2 --seeds 1 --budget 640 --max-transitions 1 --verbose
```

The live demo is illustrative only; statistical claims use the 30-seed matrix. Raw JSON run records contain the seed, method, transition, objective evaluations, convergence history, final Pareto front summary and selected held-out suite outcome. CSV analysis tables include transition-level results, adjusted p-values, effect sizes and wins/ties/losses.

The editable PPTX is already included. Its builder and chart-workbook patch are in `report/deck/`; rebuilding it uses the bundled Artifact Tool runtime and the paths configured in `report/deck/build_llm8_deck.mjs`.

## Repository map

```text
data/VP8/                    dataset and provenance
vp8sbse/                     data, fitness, NSGA-II and baseline search
experiments/                 study runner, analysis, and live demo commands
results/llm8_full_study/     2,340 raw runs, configuration, tables and manifest
report/                      final report, main slides, builders and presenter guide
tests/                       project checks
```

## Statistical analysis

For paired seeded-search contrasts, use Wilcoxon signed-rank tests. Independent random and greedy baseline contrasts use Mann-Whitney U. Holm correction is reported within contrast families and as a broader global sensitivity check. Vargha-Delaney A12 is a probability-of-superiority effect size: 0.5 indicates no directional advantage, and values nearer 1 favor the left-hand method for the metric being compared. Hypervolume is maximized; execution cost is minimized. See `results/llm8_full_study/front_quality_tests.csv`, `paired_tests.csv`, and `llm_wins_table.csv` for exact values.
