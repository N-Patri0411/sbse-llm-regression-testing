# VP8 presentation guide - corrected study

The earlier LLM8 selected-suite values and the earlier 349/390 preference count were affected by an index-versus-mask bug. Use the corrected deck and the corrected run archive.

1. Introduce the task: choose VP8 configurations to retest after a release.
2. Explain the search space: 2,256 eligible configurations and 2^2256 - 1 nonempty subsets.
3. Fitness: maximize detection D = (recall + severity recall)/2 and feature-pair coverage; minimize measured runtime cost. A qualifying regression is a runtime increase greater than 5%.
4. NSGA-II starts with 40 suites, uses non-dominated sorting, crowding distance, tournament selection, uniform crossover, mutation 0.0004 per bit and elitist replacement. All 640 evaluations include initialization.
5. Six methods share the same transitions and budget. LLM8 uses eight cached suggestions plus 32 random suites; matched random8 uses equal suite sizes. There are 30 search seeds per method and target, not 30 independent LLM responses.
6. The chart is historical training-front hypervolume against evaluations. Higher is better for that fixed hypervolume definition; it is not held-out accuracy. Preference begins at 320.
7. Training hypervolume: standard NSGA-II beats random and greedy on all nine eligible transitions; LLM8 beats standard and matched random8 on all nine after global correction. A12 direction matters: 0.223 for preference vs LLM8 favors the latter for hypervolume.
8. Corrected target recall is generally low. Four target rows are N/A because they have no qualifying regressions. On v1.6.1 to v1.7.0, LLM8 median recall is 0.000, median selected suite size is 21.5, and median target cost share is 0.510%. Zero median does not mean every run missed all regressions. No LLM8-versus-standard or matched recall comparison survives the broad global correction.
9. The fixed balanced preference changes selection, not fitness. It selected a different suite in 386/390 paired runs. Within-family tests show differences for 0 recall, 9 coverage, and 1 cost transitions. A difference is not automatically an improvement; inspect direction.
10. Conclude that LLM8 improves historical training-front quality, without a demonstrated general held-out recall or end-to-end speed advantage. All methods use 640 evaluations.

The comparison command on slide 10 uses automated preference and --overwrite. For real review, run `python -m experiments.human_preference_demo`; at 320 it displays historical candidate scores and asks for priority and cost cap. One live review is an illustration, not a human study.

Statistics: Mann-Whitney U for NSGA-II against independent random/greedy; paired Wilcoxon for the seeded comparisons; Holm controls multiple tests; A12 is a probability-of-superiority effect size with ties counting half. Historical training HV is separate from held-out R, Q, and cost. See the report for the tuning grid and validity threats.
