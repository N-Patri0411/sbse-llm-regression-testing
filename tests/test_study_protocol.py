"""Checks for the abstract-aligned study protocol and the analysis helpers."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from experiments.abstract_aligned_study import (choose_detection_point, choose_point, common_genome, filtered,
                                                load_llm_seed, matched_random_suite, pair_id)
from experiments.analyze_abstract_aligned_study import hv, nondominated
from vp8sbse.data import available_pairs, load_instance
from vp8sbse.fitness import Fitness
from vp8sbse.search import run_search

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'VP8'
POOLS = ROOT / 'results' / 'abstract_aligned_study' / 'llm_pools'


def _transition(index=-1):
    pairs = available_pairs(DATA)
    a, b = pairs[index - 1], pairs[index]
    train, target, _, _ = common_genome(filtered(load_instance(DATA, *a, .05)), filtered(load_instance(DATA, *b, .05)))
    return a, b, train, target


def test_common_genome_aligns_configurations():
    _, _, train, target = _transition()
    assert train.configuration_ids == target.configuration_ids
    assert train.n == 2256  # rtQuality=1 & twoPass=1 rows removed in every revision


def test_nsga2_and_seeded_use_exact_budget_and_same_schedule():
    _, _, train, _ = _transition()
    fit = Fitness(train)
    runs = {m: run_search(m, fit, train.n, 640, 3, population_size=40, mutation_rate=.0004,
                          seed_suites=[[1] * 5 + [0] * (train.n - 5)] if m == 'seeded' else None)
            for m in ('nsga2', 'seeded', 'random')}
    for r in runs.values():
        assert r['evaluations'] == 640
    assert [h['evaluations'] for h in runs['nsga2']['history']] == [h['evaluations'] for h in runs['seeded']['history']]


@pytest.mark.skipif(not POOLS.exists(), reason='run experiments.build_llm_pools_from_seeds first')
def test_matched_control_is_size_matched_and_from_llm_candidate_pool():
    a, b, train, target = _transition()
    bits, pool, _ = load_llm_seed(POOLS / f'{pair_id(b)}.json', train, target, 1)
    cand = pool['_candidate_indices']
    assert len(cand) == 128
    for seed in (101, 102, 130):
        ctrl = matched_random_suite(train.n, cand, sum(bits), b, seed)
        chosen = [i for i, v in enumerate(ctrl) if v]
        assert len(chosen) == sum(bits) and set(chosen) <= set(cand)
    assert matched_random_suite(train.n, cand, sum(bits), b, 101) == matched_random_suite(train.n, cand, sum(bits), b, 101)


def test_suite_choice_respects_cost_cap_and_uses_training_only():
    front = [{'cost': 5.0, 'coverage': .9, 'detection_score': .1, 'heldout': {'recall': 1.0}},
             {'cost': 8.0, 'coverage': .95, 'detection_score': .6, 'heldout': {'recall': 0.0}},
             {'cost': 50.0, 'coverage': 1.0, 'detection_score': 1.0, 'heldout': {'recall': 1.0}}]
    pref = {'max_cost': 10.0, 'coverage_weight': .5, 'cost_weight': .5}
    assert choose_detection_point(front, pref)['cost'] == 8.0
    assert choose_point(front, pref)['cost'] <= 10.0
    # No detection information (training transition without regressions): falls back to the preference rule.
    nodet = [dict(p, detection_score=None) for p in front]
    assert choose_detection_point(nodet, pref) == choose_point(nodet, pref)


def test_hypervolume_matches_monte_carlo():
    rng = np.random.default_rng(0)
    pts = [tuple(p) for p in rng.uniform(0, 1, size=(25, 3))]
    exact = hv(pts)
    samples = rng.uniform(0, 1.01, size=(200_000, 3))
    nd = np.asarray(nondominated(pts))
    dominated = np.zeros(len(samples), dtype=bool)
    for p in nd:
        dominated |= np.all(samples >= p, axis=1)
    assert exact == pytest.approx(dominated.mean() * 1.01 ** 3, abs=.01)
