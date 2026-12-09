"""Chronological held-out VP8 evaluation using prior-release information.

For target release C, the evaluator for search uses only measurements from the
previous transition A->B. The chosen suite is locked before B->C is opened.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from vp8sbse.data import Instance, available_pairs, load_instance
from vp8sbse.fitness import Fitness
from vp8sbse.search import run_search

DATA = 'data/VP8'
OUTPUT = Path('results/prospective')
BUDGET = 400
SEEDS = list(range(201, 221))
THRESHOLD = 0.05
COST_FRACTION = 0.10


def uniformly_exclude_misrecorded(instance):
    """Use the known dataset compatibility rule on all releases, prospectively."""
    rt = instance.feature_names.index('rtQuality')
    two_pass = instance.feature_names.index('twoPass')
    keep = ~((instance.features[:, rt] == 1) & (instance.features[:, two_pass] == 1))
    return Instance(instance.pair, instance.feature_names, instance.features[keep],
                    tuple(v for v, allowed in zip(instance.configuration_ids, keep) if allowed),
                    instance.old_runtime[keep], instance.new_runtime[keep], instance.regression_threshold)


def historical_seeds(instance):
    """Create diverse historical-risk seeds without reading a target release."""
    change = instance.new_runtime / instance.old_runtime - 1
    ranking = np.argsort(-change, kind='stable')
    suites = []
    for size in (5, 10, 20, 40, 80, 160, 320, 640):
        suite = np.zeros(instance.n, dtype=np.uint8)
        suite[ranking[:min(size, instance.n)]] = 1
        suites.append(suite.tolist())
    return suites


def choose_point(front, max_cost):
    """Select using only prior fitness and a predeclared maximum cost."""
    viable = [point for point in front if point['cost'] <= max_cost]
    if not viable:
        return min(front, key=lambda point: point['cost'])
    return max(viable, key=lambda point: (2 * (point['recall'] or 0) + point['coverage'],
                                          -point['cost']))


def run(output_dir=OUTPUT):
    from scipy.stats import mannwhitneyu

    output = Path(output_dir)
    protected = ('runs.json', 'comparisons.csv', 'design.json')
    existing = [str(output / name) for name in protected if (output / name).exists()]
    if existing:
        raise FileExistsError('Refusing to overwrite existing prospective results: ' + ', '.join(existing))
    output.mkdir(parents=True, exist_ok=True)
    pairs = available_pairs(DATA)
    detail = []
    for previous, target in zip(pairs, pairs[1:]):
        assert previous[1] == target[0]
        train = uniformly_exclude_misrecorded(load_instance(DATA, *previous, THRESHOLD))
        objective = Fitness(train)
        informed = historical_seeds(train)
        cap = COST_FRACTION * float(train.new_runtime.sum())
        locked = []
        for seed in SEEDS:
            for label, method in [('random', 'random'), ('nsga2', 'nsga2'), ('historical_seeded', 'seeded')]:
                result = run_search(method, objective, train.n, BUDGET, seed, population_size=40,
                                    mutation_rate=.0004,
                                    seed_suites=informed if method == 'seeded' else None)
                point = choose_point(result['front'], cap)
                locked.append({'method': label, 'seed': seed, 'selected_ids': [train.configuration_ids[i] for i in point['suite']],
                               'estimated_recall': point['recall'], 'estimated_coverage': point['coverage'],
                               'estimated_cost': point['cost'], 'search_seconds': result['elapsed_seconds']})
        # Only now expose the target measurements. A changed candidate set would
        # require an explicit availability policy, so fail rather than leak it.
        future = uniformly_exclude_misrecorded(load_instance(DATA, *target, THRESHOLD))
        if train.configuration_ids != future.configuration_ids:
            raise ValueError(f'Candidate identities differ between {previous} and {target}')
        truth = Fitness(future)
        lookup = {key: i for i, key in enumerate(future.configuration_ids)}
        for entry in locked:
            selected = np.zeros(future.n, dtype=np.uint8)
            for key in entry['selected_ids']:
                selected[lookup[key]] = 1
            actual = truth(selected)
            entry.update({'training_pair': '__'.join(previous), 'instance': '__'.join(target),
                          'threshold': THRESHOLD, 'budget': BUDGET, 'cost_target': cap,
                          'heldout_regressions': truth.regression_count,
                          'actual_recall': actual['recall'] if truth.regression_count else None,
                          'actual_coverage': actual['coverage'], 'actual_cost': actual['cost'],
                          'actual_cost_fraction': actual['cost'] / float(future.new_runtime.sum()),
                          'actual_severity': actual['severity'],
                          'suite_size': len(entry['selected_ids'])})
            detail.append(entry)
        print(f'Completed {previous} -> held-out {target}, {truth.regression_count} regressions', flush=True)
    (output/'runs.json').write_text(json.dumps(detail, indent=2, allow_nan=False), encoding='utf8')
    rows = []
    pairs = sorted({r['instance'] for r in detail})
    for pair in pairs:
        for left, right in [('nsga2', 'random'), ('historical_seeded', 'nsga2')]:
            a = [r for r in detail if r['instance'] == pair and r['method'] == left]
            b = [r for r in detail if r['instance'] == pair and r['method'] == right]
            av = [r['actual_recall'] for r in a if r['actual_recall'] is not None]
            bv = [r['actual_recall'] for r in b if r['actual_recall'] is not None]
            if not av or not bv:
                continue
            probability = sum((x > y) + .5 * (x == y) for x in av for y in bv) / (len(av) * len(bv))
            rows.append({'instance': pair, 'first': left, 'second': right,
                         'median_recall_first': median(av), 'median_recall_second': median(bv),
                         'median_actual_cost_fraction_first': median(r['actual_cost_fraction'] for r in a),
                         'median_actual_cost_fraction_second': median(r['actual_cost_fraction'] for r in b),
                         'a12_first_greater': probability,
                         'p_unadjusted': float(mannwhitneyu(av, bv, alternative='two-sided').pvalue),
                         'heldout_regressions': a[0]['heldout_regressions']})
    with (output/'comparisons.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {'design': 'prior A->B labels and B cost only; lock suite then score held-out B->C',
                'risk_proxy': 'repeat of prior regression indicator; no fitted model', 'pairs': len(pairs),
                'budget': BUDGET, 'search_seeds': SEEDS, 'threshold': THRESHOLD, 'runs': len(detail),
                'cost_target': '10% of previous release full-suite cost',
                'eligibility': 'exclude rtQuality and twoPass jointly in all releases and require identical eligible IDs',
                'selection': 'Among archived suites within estimated cost target, maximize 2 * estimated recall + pair coverage; if none, choose lowest estimated cost',
                'significance': 'Mann–Whitney p-values unadjusted, exploratory; A12 gives probability first exceeds second with half for ties',
                'warning': 'Training data are measured prior releases from one system/workload; labels and cost at B->C only accessed after suite lock. Estimated cost constraints may not hold at deployment.'}
    (output/'design.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    print(f'Saved {len(detail)} runs, {len(rows)} comparisons to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(OUTPUT), help='Fresh output directory for the run results')
    arguments = parser.parse_args()
    run(arguments.output)
