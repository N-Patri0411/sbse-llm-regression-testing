"""Regression tests for the offline held-out entry point."""
import unittest

from experiments.final_study import DATA, cached_suites, paired_sign_test, run_transition
from experiments.prospective import uniformly_exclude_misrecorded
from vp8sbse.data import load_instance


class FinalStudyChecks(unittest.TestCase):
    def test_cache_matches_prior_transition(self):
        target = ('v0.9.5', 'v0.9.6')
        train = uniformly_exclude_misrecorded(load_instance(DATA, 'v0.9.2', 'v0.9.5'))
        suites, provenance = cached_suites(train, target)
        self.assertEqual([len(s) for s in suites], [4, 8, 12, 16, 24, 32, 48, 64])
        self.assertGreater(provenance['api_seconds'], 0)
        wrong_train = uniformly_exclude_misrecorded(load_instance(DATA, *target))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            cached_suites(wrong_train, target)

    def test_paired_sign_test_counts_ties(self):
        self.assertEqual(paired_sign_test([0, 0]), (0, 0, 2, 1))
        self.assertEqual(paired_sign_test([1, 1, 1, 0]), (3, 0, 1, .25))

    def test_held_out_searches_spend_equal_budget(self):
        rows, _ = run_transition(
            ('v0.9.5', 'v0.9.6'), ('v0.9.2', 'v0.9.5'), [501],
            ('nsga2', 'llm8', 'matched8'), 40,
        )
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row['evaluations'], 40)
            self.assertEqual(row['target_regressions'], 1)
            self.assertEqual(row['size'], len(set(row['selected_ids'])))
            self.assertEqual(row['recall'], row['detected'])


if __name__ == '__main__':
    unittest.main()
