# Corrected LLM8 study results

Earlier held-out values were affected by an index-versus-mask error. The corrected 2,340-run study and selected-suite audit are in `results/llm8_corrected_20261210`; the correction is documented in `report/HELDOUT_CORRECTION.md`.

- NSGA-II exceeds random and greedy training-front hypervolume on all 9 eligible transitions after global Holm correction.
- LLM8 exceeds standard NSGA-II and size-matched random8 training-front hypervolume on all 9 eligible transitions after global Holm correction. All 2,340 rerun training HV values match the earlier records.
- No LLM8-versus-standard or LLM8-versus-matched held-out recall comparison survives global Holm correction across 220 tests.
- The preference-guided variant selects a different final suite in 386/390 pairs. Within-family corrected differences occur on 0 recall, 9 coverage, and 1 cost transitions; see the CSVs for directions and global correction.
- Every run uses 640 evaluations; concurrent worker batches and excluded LLM response-generation time mean these results do not demonstrate an end-to-end speedup.

Reproduce the analysis from the raw archive as described in the repository README. The formal 30 search seeds reuse fixed LLM proposals and do not measure variability across new model responses.
