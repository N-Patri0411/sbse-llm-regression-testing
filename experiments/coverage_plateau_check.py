"""Measure random-suite pair coverage on the representative training transition."""
import json
import random
import statistics
from pathlib import Path

from experiments.abstract_aligned_study import filtered
from vp8sbse.data import load_instance
from vp8sbse.fitness import Fitness


def main():
    fitness = Fitness(filtered(load_instance(Path('data/VP8'), 'v1.5.0', 'v1.6.1', .05)))
    rng = random.Random(42)
    result = {'training_pair': 'v1.5.0__v1.6.1', 'seed': 42, 'samples_per_size': 100,
              'eligible_pairs': fitness.pair_count, 'coverage_by_suite_size': {}}
    for size in (1, 5, 10, 20, 40):
        values = []
        for _ in range(100):
            mask = [0] * fitness.instance.n
            for index in rng.sample(range(fitness.instance.n), size):
                mask[index] = 1
            values.append(fitness(mask)['coverage'])
        result['coverage_by_suite_size'][size] = {'median': statistics.median(values),
                                                  'min': min(values), 'max': max(values)}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
