# Held-out evaluation correction

The previous `experiments/llm8_comparison.py` in commit `2f9af50` treated `chosen['suite']` as a
binary mask. Search candidates actually contain a list of selected configuration
indices. Enumerating that index list and keeping nonzero values therefore produced
different configuration indices, dropping index zero and selecting positions in
the list rather than the selected configurations.

The corrected runner passes the selected index list directly to the held-out
evaluator and maps the same indices to configuration IDs. The regression test
`tests/test_llm8_holdout.py` includes index zero and a non-contiguous suite; it
checks both the scorer input and the saved IDs.

The earlier `results/llm8_full_study/` local records were produced by the affected
runner. Their selected-suite held-out recall, severity recall, coverage, cost,
selected IDs, derived statistical tables and preference-suite-change counts are
superseded and must not be used as final evidence. The bug was downstream of the
search itself and does not change its training objective evaluations or fronts;
the complete rerun must still verify the training hypervolume records.

The old 2,340 records remain locally for audit, but were not tracked in the
previous repository commit. Their stored records do not identify the producing
commit, so exact provenance cannot be proven from metadata alone. They are
consistent with the buggy runner and their held-out summaries are superseded.
The corrected study was rerun from the fixed runner into a new directory, and
its raw records and verification results are included in the submission archive.
All 2,340 corrected training hypervolumes match the older records, and independent
held-out recomputation passed for all corrected records. Mann-Whitney U,
Wilcoxon, A12 and Holm results were independently recalculated from those records.
The one-seed detection-focused variant is exploratory and cannot be
presented as a 30-run study. The related `abstract_aligned_study.py`,
`human_preference_demo.py`, `live_demo.py`, `pool_size_study.py` and
`prospective.py` call sites were checked: they use selected indices directly or
explicitly convert a real binary mask before scoring. No legacy indexing option
is retained in the final LLM8 runner.
