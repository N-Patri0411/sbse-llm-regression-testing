# Grading criteria coverage

This checklist describes what is present; it does not predict a grade. The
reported 2,340-run study uses cached LLM suites and the fixed balanced profile.
Live generation and natural-language preference translation were added after
that study and are not part of its reported statistical claims.

## Presentation (50 points)

| Criterion | Where addressed | Remaining limitation |
|---|---|---|
| 1.1 Search space (7) | Slides 2-3 and report section 3: nonempty binary suites over 2,256 eligible configurations. | Explain why the exclusion rule and intersections are applied. |
| 1.2 Fitness rigor (7) | Slide 3 and report section 3: recall, severity recall, coverage, detection and cost are mathematically defined. | No-regression transitions have undefined recall; acknowledge cost and coverage proxies. |
| 1.3 Operators (6) | Slide 4, report section 3 and `vp8sbse/search.py`. | Explain tournament selection, crossover, mutation and crowding. |
| 1.4 Live run (5) | `python -m vp8sbse study ... --verbose`; `experiments/human_preference_demo.py` supports a real preference entry. | Presentation was delivered; only the presenter can confirm what was demonstrated. |
| 1.5 Novelty (8) | Eight cached LLM starts versus standard and size-matched random initialization; optional feedback translation and live generation. | Hybrid LLM/evolutionary testing exists; the optional new functions have not been evaluated in the formal 30-run matrix. |
| 1.6 Result analysis (7) | Slides 6-9, report section 5 and transition-level CSVs; held-out failure example with suite size, cost and recall. | Plausible explanations for missed regressions are hypotheses, not established causes. |
| 1.7 Communication (10) | Twelve-slide deck, speaker notes and `report/presenter_guide.md`. | Individual team-member readiness and question responses cannot be verified by the repository. |

## Repository and report (50 points)

| Criterion | Where addressed | Remaining limitation |
|---|---|---|
| 2.1 Baseline comparison (10) | Six methods use identical eligible instances and 640-evaluation budgets in the corrected 2,340-run study. | Compare training HV separately from held-out suite results. |
| 2.2 Statistical validity (8) | Thirty search seeds per method/transition; Mann-Whitney U, paired Wilcoxon, Holm and A12; `experiments/verify_statistics.py`. | The 30 runs reuse the same cached LLM responses; they do not measure model-response variability. |
| 2.3 Parameter tuning (7) | `experiments/run_tuning.py`, nine config files, `results/tuning/selection.json` and `results/tuning_evidence.tar.gz`. | Small exploratory tuning grid; a tuning pair overlaps the later study. |
| 2.4 Algorithm execution (5) | Modular data, evaluator and search; cached/live study commands and tests. | Live API behavior depends on network, account, billing and model availability. |
| 2.5 Code quality (5) | `vp8sbse/fitness.py` is separate from `search.py`, with LLM and preferences in separate modules. | Historical helper modules remain for reproducibility and tests. |
| 2.6 Reproducibility (5) | Detailed README, environment template, pinned dependencies, committed raw-run archive, caches, scripts and verification. | Verified on Python 3.14/Windows; exact wall time is not reproducible, and live model responses vary. |
| 2.7 Literature survey (10) | Report section 2 discusses NSGA-II, VP8, product-line testing, EvoSuite, EvoGPT and language-model evolutionary strategies. | Scope is a focused survey, not a systematic literature review; the claimed contribution is the VP8 comparative study. |

The submitted final report is seven pages. The twelve-slide deck includes the post-demo hypervolume clarification, larger-budget pilot, coverage-plateau diagnostic and seeding reference.
The earlier
held-out indexing error and affected outputs are explained in
`HELDOUT_CORRECTION.md`. Re-extract the committed raw archive and run the
verification commands in the README before submission. The cache-based
comparison and the translated-preference/live workflows should be described
separately when discussing the study's results.
