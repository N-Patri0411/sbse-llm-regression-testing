# VP8 Regression-Test Suite Selection with NSGA-II and LLM Seeding: An 8+32 Follow-up Study

Nishanth Patri and Bharath Kamma

## Abstract

After each VP8 release, engineers must decide which configurations to retest. We model that choice as a multi-objective search. Our comparison includes NSGA-II, random search, a coverage-greedy baseline, and an eight-suite LLM initialization with a size-matched random control. Across 13 target transitions, six methods and 30 search seeds, each run uses 640 objective evaluations. The LLM-versus-standard training-front comparison is globally significant on 9 of nine eligible transitions. On held-out recall, 0 of 9 LLM-versus-standard transition tests survive correction across all 220 held-out tests. These retrospective results separate training-front quality from future-transition detection; they do not establish an end-to-end speedup.

## 1. Introduction and motivation

Regression testing after a release is difficult for configurable software. A performance slowdown may appear only under a particular combination of options, so testing the default configuration is not enough. VP8's measured configuration set contains 2,736 rows per revision. The source data documents an execution discrepancy for the `rtQuality=1`, `twoPass=1` configurations from v1.4.0 onward. We remove those 480 rows from every revision to maintain one consistent comparison universe, leaving 2,256 configurations.

Each possible retest suite is a nonempty subset of these configurations. There are 2^2256 − 1 possible suites. An engineer cannot inspect all these suites by hand. We therefore use search-based software engineering (SBSE) to compare candidate suites on regression detection, option-pair coverage and execution cost.

The primary contribution remains a student-designed NSGA-II formulation and its comparison with simple baselines. The LLM study is an extension to the submitted abstract's one-suite seed: we test eight LLM proposals in the initial population and compare them with both standard NSGA-II and a size-matched random seed population. This change asks whether a richer set of LLM-created starting points helps the optimizer explore better training fronts.

## 2. Related work

NSGA-II is an elitist multi-objective genetic algorithm. It ranks candidate solutions by Pareto dominance and uses crowding distance to keep the front diverse [2]. Henard et al. use a genetic algorithm for product-line test generation, balancing pairwise coverage, number of products and test cost [3]. Kaltenecker et al. measured performance evolution in configurable systems, including VP8 [1]. Lange et al. study language models as evolutionary recombination operators on synthetic and neuroevolution tasks [4]; that is related to, but different from, the initialization studied here. Our contribution tests cached LLM suite initialization against ordinary and size-matched random starts for retrospective VP8 regression-suite selection; we do not claim these sources directly establish this specific initialization approach as novel.

EvoSuite optimizes whole test suites for code coverage using evolutionary search [5]. Fraser and Arcuri also studied seeding strategies in search-based unit testing [7], establishing that informed initialization predates our work. EvoGPT combines LLM-generated unit tests and genetic optimization guided by mutation score [6]. Both address generated unit tests rather than selecting measured VP8 configurations across releases. Our comparison instead isolates initialization using the same evaluator and budget, and checks whether historical search quality transfers to held-out performance regressions. This is a scoped comparison rather than a claim that hybrid LLM-evolutionary testing is new.

## 3. Problem formulation

### Representation

An eligible configuration is one fixed set of VP8 encoder option values. A test suite is a binary vector with 2,256 entries. Each entry is either 0 or 1, and at least one entry must be 1. Entry i corresponds to configuration i: 1 means include it in the suite and 0 means leave it out. The same ordered configuration IDs are used when matching a training transition to its next release.

### Fitness and objectives

For release transition A to B, a configuration is a qualifying regression if its measured runtime increased by more than 5 percent. This is computed as (runtime in B divided by runtime in A) minus 1, greater than 0.05. Regression recall is:

Regression recall = selected qualifying regressions / all qualifying regressions.

For delta_i = runtime_B(i)/runtime_A(i) - 1 and G = {i: delta_i > 0.05}, severity recall SR(S) = sum(delta_i for i in S intersect G) / sum(delta_i for i in G). The optimized detection objective is D(S) = 0.5 R(S) + 0.5 SR(S); R and SR are also reported separately. If the transition has no qualifying regressions, recall is undefined rather than zero, and the search uses coverage and cost for that transition.

Feature-pair coverage Q(S) is the fraction of distinct eligible value pairs across VP8 feature columns represented by at least one selected configuration. Execution cost C(S) is the sum of measured later-release runtimes for configurations in S. The optimizer maximizes D and Q while minimizing C. Severity is also reported separately. This is a retrospective benchmark: held-out later-release labels are used only to score the selected suite after search, never to guide the search.

### Search operators and landscape

NSGA-II uses 40 suites, binary tournament selection by non-dominated rank and crowding distance, uniform crossover, per-bit mutation probability 0.0004, and elitist replacement. An empty child is repaired by setting one uniformly chosen bit, creating a singleton; this can bias repaired offspring toward small suites, but repair frequency was not recorded and its impact is unknown. Each search is capped at 640 objective evaluations, including the initial population: 40 initial suites plus 600 subsequent evaluations (15 additional 40-evaluation batches). The 640 count is the search budget, not 640 generations.

The landscape combines discrete recall jumps, overlapping feature-pair coverage, and a cost objective that often favors small subsets. Recall can stay flat until a suite contains a rare regressing configuration. Coverage saturates after representative option combinations appear. These competing objectives create plateaus and tradeoffs; a single weighted score would hide them. NSGA-II retains a set of non-dominated alternatives, so it fits this landscape better than a single-solution hill climber.

## 4. Experimental design

The source contains 15 VP8 revisions and 14 adjacent measured release changes. The chronological protocol uses the first change as training context, then evaluates 13 following target transitions. For each target, search sees only the immediately prior training transition. It selects one solution from the final training Pareto front using a 10%-of-full-training-cost limit and equal weights on coverage and cost savings; if no front solution satisfies the limit, it selects the cheapest. This can favor small, broad-coverage suites even when another suite catches more regressions. The locked suite is then scored on the target transition.

Parameters were tuned using populations 10, 20, and 40 and mutation rates 0.0002, 0.0004, and 0.0008 on two training pairs with three seeds and budget 120 per configuration. Population 40 and mutation 0.0004 achieved the highest mean normalized hypervolume under the recorded criterion (`results/tuning/selection.json`). This small exploratory grid includes one pair subsequently used in the broader study and is a limitation, not an independent tuning benchmark.

Six methods are compared. Random search samples suites independently. Coverage-greedy repeatedly evaluates sampled additions and keeps the best coverage-cost move. Standard NSGA-II starts from 40 random suites. LLM8+NSGA-II starts with eight cached LLM suites and 32 random suites. The preference-guided variant uses the same population but receives the fixed preference profile at the midpoint. The size-matched random8+NSGA-II control replaces each of the eight LLM suites with a random suite of exactly the same cardinality, sampled from the full eligible configuration universe; the remaining 32 suites are identical in distribution to the baseline.

The eight LLM suites are the first accepted proposal from each of eight cached prompt batches (suite IDs 1, 6, 11, 16, 21, 26, 31, 36). This provenance rule was applied without using target outcomes. Suite sizes range from 8 to 126 configurations. The cached gpt-5.6-luna prompts included all 2,256 eligible configurations and historical prior-transition runtime changes and regression labels. They excluded held-out target-release outcomes. The fixed response pools are reused across 30 seeds; therefore, 30 stochastic runs do not mean 30 different LLM responses.

Every method receives 30 fixed seeds per target transition and the same 640-evaluation search budget. This yields 2,340 raw run records (6 × 13 × 30). Interactive preference is applied at evaluation 320. The automated proxy caps preferred cost at 10% of full-suite training cost and gives equal weights to coverage and cost savings; recall and severity weights are zero. This preference does not change the fitness function. It changes ranking among solutions at the same Pareto rank. It is a repeatable proxy, not a human-subject study or a language-model edit after review.

The submission also provides optional live suite generation and LLM translation of engineer feedback into predefined profiles before a search. These are operational extensions added after the reported runs. The reported results use cached proposals and the fixed balanced profile, and do not evaluate the live model or natural-language translator.

Search-front quality uses three-objective hypervolume only on the nine training transitions with qualifying regressions. Objectives are mapped to minimization coordinates (1-D, 1-Q, C/full cost), with reference (1.01, 1.01, 1.01); therefore the maximum is 1.01^3 = 1.030301 and values above 1 are valid. Two-objective transitions are excluded from this analysis rather than compared across different dimensions. New live logs use a separate two-dimensional area when D is undefined. Older raw logs used a constant dummy third dimension for these cases; the resulting small HV values are retained for provenance and are not used in the reported front tests. We report held-out suite outcomes separately. For paired seeded-search comparisons, tests are paired by seed with Wilcoxon signed-rank tests; NSGA-II versus independent random and greedy runs uses Mann-Whitney U. Vargha-Delaney A12 reports probability that a randomly selected left-method run has a higher value (ties count half). Holm correction is applied across eligible transitions within each contrast and metric, and across all 54 front tests or all 220 held-out metric tests as a broader sensitivity check.

## 5. Results

### 5.1 Main NSGA-II baseline and search quality

The convergence chart below follows the target v1.6.1 to v1.7.0. Its search is trained on v1.5.0 to v1.6.1. Lines show the median training-front hypervolume across 30 seeds at each 40-evaluation checkpoint. The dashed vertical line marks the preference handoff. The interactive arm changes selection pressure after the handoff; the other arms continue without that preference.

![Median training-front hypervolume over evaluations for the representative v1.5.0 to v1.6.1 training transition.](figures/llm8_convergence.png)

Across the nine eligible three-objective training transitions, standard NSGA-II's median hypervolume was 0.878 when summarizing the transition-level medians. It significantly exceeded random search and coverage-greedy on 9/9 transitions after Holm adjustment. The effect sizes were strong: median A12 was 0.951 against random search and 1.000 against coverage-greedy. This supports NSGA-II as the project's main search method for constructing a strong tradeoff front.

| Search method | Median of 9 transition median hypervolumes | 3-objective transitions |
| --- | --- | --- |
| NSGA-II | 0.878 | 9 transitions |
| LLM8 + NSGA-II | 1.026 | 9 transitions |
| Size-matched random8 + NSGA-II | 0.824 | 9 transitions |
| Preference-guided LLM8 + NSGA-II | 1.026 | 9 transitions |
| Random search | 0.689 | 9 transitions |
| Coverage-greedy | 0.062 | 9 transitions |

| Training-front contrast | Holm-significant by contrast / 9 | Global Holm / 54 tests | Median A12 | Direction |
| --- | --- | --- | --- | --- |
| NSGA-II vs random search | 9/9 | 9/54 | 0.951 | Left higher |
| NSGA-II vs coverage-greedy | 9/9 | 9/54 | 1.000 | Left higher |
| LLM8 + NSGA-II vs NSGA-II | 9/9 | 9/54 | 1.000 | Left higher |
| LLM8 + NSGA-II vs size-matched random8 | 9/9 | 9/54 | 1.000 | Left higher |
| Preference-guided vs LLM8 + NSGA-II | 9/9 | 9/54 | 0.223 | Left lower |

Coverage-greedy is a sampled-addition baseline: at each step it chooses by pair coverage and then cost, without directly optimizing detection. Its 640 evaluations cover only about 40 rounds of 16 candidates; low detection can therefore leave a small three-objective dominated volume even with high coverage. This is a limitation of this baseline and budget, not evidence that greedy is universally ineffective.

For the LLM8 arm, the initial cached suites raised training-front quality: LLM8+NSGA-II exceeded standard NSGA-II on all nine eligible transitions after both within-contrast and global correction. It also exceeded the size-matched random8 control on all nine. Median A12 was 1.000 against standard NSGA-II and 1.000 against matched random8. The matched control draws the same suite sizes from all eligible configurations, so this difference is evidence that the selected LLM suites supplied useful starting combinations for this training objective, beyond size alone. The finding is conditional on this cached set of eight proposals per transition.

### 5.2 Held-out accuracy and per-transition results

Training-front improvement does not automatically mean better regression recall on the following version. The table reports median held-out recall of the suite selected from each method's final front. N/A means the target transition has no qualifying regression and recall is undefined.

| Target transition | NSGA-II | LLM8 + NSGA-II | Matched random8 | Preference-guided |
| --- | --- | --- | --- | --- |
| v0.9.2 to v0.9.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| v0.9.5 to v0.9.6 | 0.000 | 0.000 | 0.000 | 0.000 |
| v0.9.6 to v0.9.7 | N/A | N/A | N/A | N/A |
| v0.9.7 to v0.9.7-p1 | 0.000 | 0.000 | 0.000 | 0.000 |
| v0.9.7-p1 to v1.0.0 | N/A | N/A | N/A | N/A |
| v1.0.0 to v1.1.0 | 0.004 | 0.004 | 0.004 | 0.004 |
| v1.1.0 to v1.2.0 | N/A | N/A | N/A | N/A |
| v1.2.0 to v1.3.0 | 0.000 | 0.003 | 0.000 | 0.006 |
| v1.3.0 to v1.4.0 | 0.000 | 0.000 | 0.000 | 0.000 |
| v1.4.0 to v1.5.0 | N/A | N/A | N/A | N/A |
| v1.5.0 to v1.6.1 | 0.019 | 0.009 | 0.019 | 0.019 |
| v1.6.1 to v1.7.0 | 0.000 | 0.000 | 0.000 | 0.000 |
| v1.7.0 to v1.8.0 | 0.000 | 0.000 | 0.000 | 0.000 |

For LLM8 versus standard NSGA-II, 1 of 9 eligible target recall comparisons survive within-family correction and 0 survive global correction. For LLM8 versus matched random8, the corresponding counts are 0 of 9 and 0. A significant two-sided test indicates a difference, not automatically a win for LLM8. Equal transition medians can accompany a significant paired distribution difference.

| Held-out recall contrast | Within-contrast Holm significant | Global Holm significant |
| --- | --- | --- |
| LLM8 + NSGA-II vs NSGA-II | 1/9 | 0/220 |
| LLM8 + NSGA-II vs matched random8 | 0/9 | 0/220 |
| Preference-guided vs LLM8 + NSGA-II | 0/9 | 0/220 |

For LLM8 versus matched random8, held-out cost differs on 1 of 13 transitions after within-contrast correction and 0 after global correction. A larger cost share is a tradeoff, not an improvement; A12 in the CSV describes higher values, so its direction must be interpreted accordingly for cost.

On training transition v1.5.0 to v1.6.1, a fixed-seed diagnostic sampled 100 random suites per size. Median pair coverage was 0.754, 0.896, 0.959 and 0.989 for suites of 5, 10, 20 and 40 configurations, respectively (1,077 eligible pairs). This supports a coverage plateau: many configurations cover overlapping option pairs. The balanced final selector assigns no weight to recall or severity, so a small suite can win its coverage-cost tradeoff while missing regressions. These observations do not prove a single cause for every held-out miss.

For target v1.6.1 to v1.7.0, the target has 8 qualifying regressions. The LLM8-selected suites have median size 21.5, median held-out cost share 0.510%, and median held-out recall 0.000. These are observed values. The balanced selector may favor low-cost, broad suites that miss regressions; historical regressions may also fail to recur. The study does not establish which mechanism caused each miss. The following tables give the transition-specific training and held-out tests.

| Training-front contrast | Raw p | Holm within contrast | Global Holm (54 tests) | A12 (higher HV better) |
| --- | --- | --- | --- | --- |
| NSGA-II vs random search | <0.0001 | <0.0001 | <0.0001 | 0.917 |
| NSGA-II vs coverage-greedy | <0.0001 | <0.0001 | <0.0001 | 1.000 |
| LLM8 + NSGA-II vs NSGA-II | <0.0001 | <0.0001 | <0.0001 | 0.891 |
| LLM8 + NSGA-II vs size-matched random8 | <0.0001 | <0.0001 | <0.0001 | 0.914 |
| Preference-guided vs LLM8 + NSGA-II | <0.0001 | <0.0001 | <0.0001 | 0.259 |

| Held-out contrast | Metric | Raw p | Holm within metric family | Global Holm (220 tests) | A12 (higher value) |
| --- | --- | --- | --- | --- | --- |
| LLM8 vs NSGA-II | recall | 0.0833 | 0.5829 | 1.0000 | 0.450 |
| LLM8 vs matched random8 | recall | 0.0833 | 0.5829 | 1.0000 | 0.450 |
| Preference-guided vs LLM8 | recall | 1.0000 | 1.0000 | 1.0000 | 0.500 |
| LLM8 vs matched random8 | cost_fraction | 0.0234 | 0.2575 | 1.0000 | 0.362 |

Across the principal NSGA-based methods, the median of transition-level median recall is 0.000 for standard NSGA-II, 0.000 for LLM8+NSGA-II, and 0.000 for matched random8. A zero median does not imply that no individual run found regressions. We show each transition and count ties rather than relying on a single pooled average.

### 5.3 Preference-guided continuation

At evaluation 320 the interactive arm applies a balanced preference for coverage and lower execution cost under a fixed 10% training-cost target. The original fitness objectives remain unchanged. This automated profile is not an LLM edit or human study. It changes the selected final suite in 386 of 390 paired interactive-versus-LLM8 runs. Within-family corrected differences appear on 0 recall, 9 coverage, and 1 cost transitions; direction and magnitude require the per-transition table.

### 5.4 Search time and evaluation budget

Each formal search uses the same 640 objective evaluations. The median search time (median of transition-level medians) was 0.524 s for standard NSGA-II, 0.528 s for LLM8+NSGA-II, and 0.517 s for matched random8. Worker batches ran concurrently, so local contention can affect timing. Cached LLM generation and network delay are excluded, and no end-to-end speedup is established.

After presenting the initial results, we investigated whether a larger search budget changed the outcome. We repeated one target transition with seeds 201–203 at 3,000 evaluations and compared them with their original 640-evaluation records. Median training HV changed from 0.696 to 0.864 for NSGA-II, 0.771 to 0.823 for LLM8, and 0.052 to 0.355 for greedy. Median held-out recall remained zero in these three runs for each method. These are exploratory, single-transition results, not a replacement for the 30-run study or evidence of a general ranking reversal. They show that 640 is a constrained budget and that search quality can change with more evaluations.

## 6. Interpretation and threats to validity

The results answer two different questions. On the historical transition, eight LLM seed suites improved the Pareto front against both ordinary random initialization and a same-size random control. The selected suites did not show a reliable recall advantage on the following transition. The model receives information about earlier regressions, but a slowdown in one transition need not recur in the next. Future prediction needs stronger prospective inputs, such as code changes or configuration-sensitive performance models.

Internal validity is limited by the fixed cached response pools: independent search seeds estimate NSGA-II stochasticity conditional on the selected LLM responses, not model-response variability. Historical labels are available in the retrospective data and would need to be available at the equivalent point in a real release workflow. The 5% threshold may treat measurement noise as a regression; threshold sensitivity was not evaluated in this 8+32 matrix. The matched random control equalizes suite size but does not reproduce the model's proposal distribution.

Construct validity depends on three proxies. Feature-pair coverage measures breadth but is not fault coverage. Summed measured runtime is a proxy for execution cost, not full build and test wall time. The balanced preference profile is a fixed rule that represents one expressed tradeoff, not evidence from a study with multiple human engineers. Hypervolume depends on a fixed objective normalization and reference point; all front comparisons here use the same transition and reference within each contrast.

External validity is limited to VP8, the observed workloads and the recorded machine measurements. The results cannot establish that LLM seeding will improve test selection for another configurable system or a future release. Statistical tests are run per transition, with Holm correction and A12 reported; the 30 stochastic seeds do not create 30 independent software projects.

## 7. Conclusion

The project first defines and evaluates a conventional NSGA-II search for selecting VP8 regression test suites. It beats random search and coverage-greedy on training-front hypervolume across all nine three-objective transitions. In the added 8+32 comparison, cached LLM suites improve that training-front quality beyond both NSGA-II's random initialization and same-size random suites. This is the strongest evidence that pre-seeding helped in this study.

We did not establish a corresponding gain in held-out recall. All methods used the same number of evaluations in the main comparison. Midpoint preference changes which tradeoff the search favors without changing the fitness function; transition-specific held-out differences are reported above. Future work should collect independent LLM responses and evaluate changes prospectively, with code diffs and a broader set of systems.

## Reproducibility and artifacts

The corrected raw data consists of one JSON record per method, transition and seed. The repository contains these records in `results/llm8_corrected_20261210/raw_runs.zip`; extract them into `runs/` as described in the README. Run `python -m experiments.llm8_comparison --output results/llm8_corrected_20261210 --analyze-only` to recreate tables, then `python report/build_llm8_final.py` and `python report/build_report.py`. The previous held-out results are invalid due to an index-versus-mask error, described in `report/HELDOUT_CORRECTION.md`. The live demo is separate from the statistical evidence.

## References

[1] C. Kaltenecker, S. Muehlbauer, A. Grebhahn, N. Siegmund, and S. Apel, "Performance evolution of configurable software systems: an empirical study," *Empirical Software Engineering*, vol. 28, 2023. https://doi.org/10.1007/s10664-023-10338-3

[2] K. Deb, A. Pratap, S. Agarwal, and T. Meyarivan, “A fast and elitist multiobjective genetic algorithm: NSGA-II,” *IEEE Transactions on Evolutionary Computation*, vol. 6, no. 2, pp. 182-197, 2002. https://doi.org/10.1109/4235.996017

[3] C. Henard, M. Papadakis, G. Perrouin, J. Klein, and Y. Le Traon, "Multi-objective test generation for software product lines," *Proceedings of the 17th International Software Product Line Conference*, 2013. https://orbilu.uni.lu/bitstream/10993/9918/1/p62-henard.pdf

[4] R. T. Lange, Y. Tian, and Y. Tang, "Large Language Models As Evolution Strategies," arXiv:2402.18381, 2024.

[5] G. Fraser and A. Arcuri, "Evolutionary Generation of Whole Test Suites," 2011. https://www.st.cs.uni-saarland.de/publications/files/fraser-qsic-2011.pdf

[6] L. Broide and R. Stern, "EvoGPT: Enhancing Test Suite Robustness via LLM-Based Generation and Genetic Optimization," arXiv:2505.12424, 2025. https://arxiv.org/abs/2505.12424

[7] G. Fraser and A. Arcuri, "The Seed is Strong: Seeding Strategies in Search-Based Software Testing," ICST, 2012. https://www.evosuite.org/wp-content/papercite-data/pdf/icst12.pdf
