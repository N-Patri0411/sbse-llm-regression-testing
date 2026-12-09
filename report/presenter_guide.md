# Presenter guide

Use this with the 10-slide deck, followed by the live search demo and questions. The talk is structured to introduce the student-designed NSGA-II formulation first, then present the cached LLM initialization comparison.

## Slide-by-slide talk track

1. **Task:** VP8 has thousands of measured encoder configurations. Testing every one after every release can be costly, so choose a suite that balances regression detection, configuration breadth and runtime cost.
2. **Search space:** 2,256 valid configurations remain after excluding the documented inconsistent `rtQuality=1`, `twoPass=1` records. A suite is any nonempty subset, giving 2^2256 - 1 possibilities.
3. **Fitness:** represent the suite as a binary vector. The three objectives are detection score (average of recall and severity recall), feature-value-pair coverage, and summed later-release runtime. Maximize the first two and minimize cost.
4. **NSGA-II:** rank by Pareto dominance, maintain spread with crowding distance, recombine suites with uniform crossover, mutate bits at probability 0.0004, and keep the best non-dominated candidates. This fits a landscape with plateaus and tradeoffs.
5. **Convergence:** the chart shows median training-front hypervolume over the same 640 evaluations. At evaluation 320 the preference arm changes selection pressure. Hypervolume summarizes the search front; it is not held-out regression recall.
6. **Controlled methods:** explain the six arms. In particular, LLM8 uses eight cached model suites plus 32 random suites, and matched random8 uses random suites from the full eligible universe with exactly matching suite sizes. All methods use the same budget and data.
7. **Training-front result:** standard NSGA-II improves over random and greedy. LLM8 improves training-front hypervolume over standard NSGA-II and the matched-size control on all nine eligible transitions after the global correction. A12 near 1 favors the left-hand method for hypervolume.
8. **Held-out results:** each final suite is selected using historical transition data and then scored on the next target transition. Recall is not consistently better; only one of 220 global comparisons for LLM8 versus matched random survives correction. This is a retrospective benchmark, not proof of future-release prediction.
9. **Preference:** the preference rule changes which candidates are favored, not the fitness objectives. It changed 349 of 390 paired final suite choices, without a robust held-out recall gain. It is a fixed proxy, not an LLM editing step or human-subject study.
10. **Conclusion and demo:** LLM seeding improved the training front beyond random initialization and suite size alone in this VP8 study. It did not demonstrate higher recall on every transition or fewer evaluations / faster total processing. Run the command below and then invite questions.

## Important terms in plain English

- **Configuration:** one complete combination of VP8 encoder options.
- **Suite:** the configurations selected to rerun after a release.
- **Genotype:** the suite's binary vector; a 1 includes a configuration, a 0 leaves it out.
- **Fitness/objectives:** computable measures that define what search should improve: detection, feature-pair coverage and cost.
- **Regression recall:** the fraction of qualifying slowdowns included in the chosen suite.
- **Severity recall:** the fraction of the total slowdown magnitude included in the suite.
- **Pareto front:** candidate suites where improving one objective requires giving something up on another.
- **Hypervolume:** a summary of Pareto-front quality and spread; higher is better under the study's fixed normalization.
- **A12:** the chance that one randomly selected run from method A has a better metric value than one run from method B; 0.5 is even. The preferred direction depends on the metric.
- **Holm correction:** a safeguard against false positives when many statistical comparisons are made.
- **Evaluation:** computing the objective values for one candidate suite. 640 evaluations is a budget, not 640 generations or 640 full-suite test executions.
- **Transition:** one adjacent release comparison, such as v1.6.1 to v1.7.0.

## Live search command

From the repository root:

```sh
python -m experiments.llm8_comparison --output results/live_demo --methods nsga2 llm8_nsga2 interactive_llm8_nsga2 --seeds 1 --budget 640 --max-transitions 1 --verbose
```

This is one illustrative real-data run. It is not the statistical evidence; the results use 30 seeds on all 13 transitions. The experiment matrix's run logs are in `results/llm8_full_study/runs/`.

## Likely questions

**Why can NSGA-II beat the LLM?** The LLM supplies starting candidates, not an optimizer. NSGA-II then explores and recombines them. In this study, the eight LLM starts helped the training front beyond both ordinary random starts and a size-matched random control, but this did not transfer into a uniform next-release recall gain.

**Did the LLM make NSGA-II faster?** No. All methods used 640 objective evaluations, and model generation time is excluded from the cached study's search-time measurement.

**Did preference change the fitness function?** No. It changes selection pressure among candidates at the midpoint while the three fitness objectives remain the same.

**Can we claim the LLM predicts future regressions?** Not from this retrospective experiment. The LLM saw historical runtime changes, while target outcomes were withheld. Future prospective prediction would need to use information available before the target release is measured, such as code changes.

**Are the 30 seeds 30 independent LLM responses?** No. They vary the stochastic search while reusing the same cached response pool. Fresh LLM response variability remains future work.
