# 8 LLM suites + 32 random: 13-transition results

## Design and scope

This is an expanded follow-up to the submitted one-LLM-suite abstract. It compares six methods on 13 chronological VP8 target transitions, with 30 stochastic runs per method per transition (2,340 records total). Every search uses 640 objective evaluations, including the 40-suite initial population. The six methods are random search, coverage-greedy, standard NSGA-II, LLM8+NSGA-II, preference-guided LLM8+NSGA-II, and a size-matched random8+NSGA-II control.

The LLM suites are the first proposal from each of eight cached prompt batches: IDs 1, 6, 11, 16, 21, 26, 31, 36. The cached Luna prompts used the full 2,256 eligible configurations and prior-transition runtime changes and regression labels, but no held-out target outcomes. The 30 seeds quantify stochastic search conditional on fixed cached responses; they are not 30 independent LLM responses.

The corrected matched-random control samples eight random suites from the full eligible configuration universe and exactly matches each LLM suite's size. The other 32 initial suites are randomized under the same rules as the NSGA-II arms. This isolates model-selected starting suites from the effect of suite size.

At evaluation 320, the preference-guided arm applies a balanced coverage/cost proxy with a 10% training-cost cap. The fitness objectives do not change. This automated rule is not an LLM editing the suites and is not a human-subject study.

## Main results

- **Standard NSGA-II is a strong baseline.** On the nine training transitions with regressions (three-objective fronts), NSGA-II beats random search and coverage-greedy on training hypervolume on all nine transitions after Holm correction. Median A12 is approximately 0.95 versus random search and 1.00 versus coverage-greedy.
- **Eight LLM suites improve the training front.** LLM8+NSGA-II beats standard NSGA-II and the full-universe size-matched random8 control on all nine eligible training transitions. These differences remain significant after Holm correction across all 54 training-front tests. Median A12 is approximately 1.00 against standard NSGA-II and 1.00 against matched random8.
- **Held-out recall is less conclusive.** LLM8 recall differs from standard NSGA-II on four of nine eligible transitions after per-contrast/per-metric correction, and from matched random8 on three of nine. Across the broader 220 held-out tests, none of the LLM-versus-standard recall comparisons and one LLM-versus-matched-random recall comparison survives global Holm correction.
- **Coverage and cost can move together.** LLM8 has significant held-out coverage differences on some transitions, but the selected suites also have higher cost share on multiple transitions. A higher cost value is worse; interpret coverage gains alongside that cost.
- **Preference guidance changes choices, but does not establish a recall gain.** It selects a different final suite in 349 of 390 paired runs. No corrected held-out recall or coverage comparison against LLM8 survives; cost differs on one transition under the within-family correction.
- **No search-speed advantage was measured.** All methods spend 640 evaluations. Median search time is roughly 0.4 seconds per run for NSGA-II and LLM8+NSGA-II in this environment. Cached LLM generation time and network latency are excluded.

The strongest defensible claim is that this cached eight-suite LLM initialization improves **training Pareto-front quality** beyond both standard NSGA-II and a size-matched random control on the VP8 historical transitions. It does not prove that future regression recall will consistently improve or that the LLM reduces total processing time.

## Statistical notes

Seed-level algorithm comparisons use paired Wilcoxon signed-rank tests where runs share seed streams; independent random and greedy baselines use Mann-Whitney U. The data reports Holm-adjusted p-values both within each contrast/metric across eligible transitions and globally across all 54 front tests or 220 held-out tests. A12 is a descriptive probability-of-superiority effect size. For hypervolume, higher is better; for held-out cost, lower is better. All-tie Wilcoxon comparisons are recorded as p=1.

Use [front_quality_tests.csv](../../results/llm8_full_study/front_quality_tests.csv) for raw and corrected training-front p-values and A12. Use [paired_tests.csv](../../results/llm8_full_study/paired_tests.csv) for held-out metrics, paired wins/losses/ties, p-values and A12. The compact transition-by-transition median and paired win table is [llm_wins_table.csv](../../results/llm8_full_study/llm_wins_table.csv). Raw outcomes and convergence traces remain in [runs/](../../results/llm8_full_study/runs/).

## Reproduction

```sh
python -m experiments.llm8_comparison --output results/llm8_reproduction --seeds 30 --budget 640
python -m experiments.llm8_comparison --output results/llm8_full_study --analyze-only
python report/build_llm8_final.py
python report/build_report.py
```

The 8+32 extension is distinguished from the original abstract's one-suite seed so the two protocols are not mixed or misreported.
