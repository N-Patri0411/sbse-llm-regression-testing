# Submission validation

Status: ready for submission, subject to the research limitations in the report.

The following checks were performed in a fresh Windows checkout using Python 3.14 and the pinned requirements:

- Installed `requirements.txt` and passed all 18 automated tests.
- Ran the documented cached quick start on one transition with all six methods and 640 evaluations per method.
- Extracted and verified all 2,340 archived run records, including the target transitions, search seeds, budgets, cached-pool metadata, and held-out suite calculations.
- Regenerated the analysis and verified 54 training-front and 220 held-out statistical comparisons with no errors. Rebuilt the report from the saved records.
- Ran the human review demonstration in automated mode, including the midpoint review and continuation.
- Used the owner's locally configured `gpt-5.6-luna` model and API key to translate a sample preference and generate eight live starting suites. A live LLM-seeded search completed 80 evaluations on one real VP8 transition. The key, temporary response, and validation clone were not committed.

Live access and cost depend on the reader's provider, credentials, and chosen model. This live smoke test validates the workflow for that configuration; it is not a new 30-run experiment or validation of every model. The submitted study uses the archived responses and the balanced preference profile. The 3,000-evaluation pilot is exploratory and covers one transition and three seeds per method.
