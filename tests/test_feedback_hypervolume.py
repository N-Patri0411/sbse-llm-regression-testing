import pytest

from experiments.llm8_comparison import volume


def test_two_objective_hypervolume_is_area_without_dummy_detection():
    front = [
        {'detection_score': None, 'coverage': 0.8, 'cost': 20},
        {'detection_score': None, 'coverage': 0.6, 'cost': 10},
    ]
    assert volume(front, 100) == pytest.approx((1.01 - 0.2) * (1.01 - 0.2) + (1.01 - 0.4) * 0.1)


def test_three_objective_hypervolume_uses_reference_point():
    front = [{'detection_score': 1.0, 'coverage': 1.0, 'cost': 0.0}]
    assert volume(front, 100) == pytest.approx(1.01 ** 3)
