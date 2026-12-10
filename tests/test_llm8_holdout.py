"""Regression test for index-list versus binary-mask suite representation."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments import llm8_comparison as study
from experiments.abstract_aligned_study import common_genome, filtered, score_holdout
from vp8sbse.data import available_pairs, load_instance
from vp8sbse.fitness import Fitness


class SelectedSuiteTest(unittest.TestCase):
    def test_selected_training_indices_are_the_indices_scored_and_saved(self):
        instance = SimpleNamespace(n=6, pair=('old', 'new'),
                                   configuration_ids=tuple('abcdef'),
                                   new_runtime=np.ones(6))
        point = {'suite': [0, 2, 5], 'detection_score': 0.5, 'recall': 0.5,
                 'severity_recall': 0.5, 'coverage': 0.5, 'cost': 3.0}
        search = {'front': [point], 'history': [], 'evaluations': 40}
        scored = []

        def score(indices, *_):
            scored.append(list(indices))
            return {'recall': 0.5, 'coverage': 0.5, 'cost_fraction': 0.5}

        with patch.object(study, 'Fitness', return_value=SimpleNamespace(regression_count=1)), \
             patch.object(study, 'run_search', return_value=search), \
             patch.object(study, 'score_holdout', side_effect=score), \
             patch.object(study, 'choose_point', return_value=point), \
             patch.object(study, 'volume', return_value=0.5):
            result = study.run_one('nsga2', 201, instance, instance, [],
                                   study.PREFERENCE, 40)
        self.assertEqual(scored[-1], [0, 2, 5])
        self.assertEqual(result['selected_suite_ids'], ['a', 'c', 'f'])
        self.assertEqual(result['selected_heldout']['recall'], 0.5)

    def test_real_selected_suite_recomputes_heldout_metrics(self):
        pairs = available_pairs(study.DATA_DIR)
        train = filtered(load_instance(study.DATA_DIR, *pairs[0], study.THRESHOLD))
        target = filtered(load_instance(study.DATA_DIR, *pairs[1], study.THRESHOLD))
        train, target, _, _ = common_genome(train, target)
        suites, _ = study.load_llm_suites(study.POOL_DIR / f'{study.pair_id(pairs[1])}.json', pairs[1], train, target)
        chosen = []
        original_choose = study.choose_point
        def capture(front, preference):
            point = original_choose(front, preference)
            chosen.extend(point['suite'])
            return point
        with patch.object(study, 'choose_point', side_effect=capture):
            record = study.run_one('nsga2', 201, train, target, suites, study.PREFERENCE, 40)
        self.assertEqual(record['selected_suite_ids'], [train.configuration_ids[i] for i in chosen])
        self.assertEqual(record['selected_heldout'], score_holdout(chosen, Fitness(target), target))


if __name__ == '__main__':
    unittest.main()
