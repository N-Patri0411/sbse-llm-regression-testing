"""Offline VP8 held-out comparison and live demo using the archived full pools."""
import argparse
import csv
import json
import random
from math import comb
from pathlib import Path
from statistics import median

import numpy as np

from experiments.prospective import choose_point, uniformly_exclude_misrecorded
from vp8sbse.analysis import hypervolume
from vp8sbse.data import available_pairs, load_instance
from vp8sbse.fitness import Fitness
from vp8sbse.search import _random_suite, run_search

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/VP8'
CACHE = ROOT / 'results/pool_size_study/seeds'
TARGETS = [('v0.9.5', 'v0.9.6'), ('v1.3.0', 'v1.4.0'), ('v1.5.0', 'v1.6.1')]
METHODS = ('nsga2', 'random', 'sampled_greedy', 'llm8', 'matched8')
SEEDS = range(501, 531)
BUDGET, POPULATION, MUTATION, THRESHOLD = 400, 40, .0004, .05
SUITE_SIZES = (4, 8, 12, 16, 24, 32, 48, 64)


def cached_suites(train, target):
    item = json.loads((CACHE / f'{"__".join(target)}_all.json').read_text())
    header, rows = item['prompt'].split('\nRows: ', 1)
    prefix = 'Feature-string column order: '
    changes = train.new_runtime / train.old_runtime - 1
    expected_rows = [
        [i, config_id, round(float(changes[i]), 5), round(float(train.new_runtime[i]), 3)]
        for i, config_id in enumerate(train.configuration_ids)
    ]
    if (item['pair'] != '__'.join(target)
            or json.loads(header.split(prefix, 1)[1]) != list(train.feature_names)
            or json.loads(rows) != expected_rows
            or item['candidate_indices'] != list(range(train.n))):
        raise ValueError(f'Cached pool does not match the historical data for {target}')
    suites = item['suites']
    if len(suites) != len(SUITE_SIZES):
        raise ValueError('Unexpected number of cached suites')
    for suite, size in zip(suites, SUITE_SIZES):
        if len(set(suite)) != size or len(suite) != size or any(
            type(i) is not int or not 0 <= i < train.n for i in suite
        ):
            raise ValueError('Cached suite has invalid configuration indices or cardinality')
    return suites, {
        'model': item['response_model'], 'api_seconds': item['api_elapsed_seconds'],
        'repaired_suites': item['repaired_suite_count'], 'random_fill': item['random_fill_total'],
    }


def mask(n, indices):
    bits = np.zeros(n, dtype=np.uint8)
    bits[list(indices)] = 1
    return bits


def front_volume(front, full_cost):
    return hypervolume([
        (1 - (point['detection_score'] or 0), 1 - point['coverage'], point['cost'] / full_cost)
        for point in front
    ])


def run_transition(target, previous, seeds, methods, budget, verbose=False):
    train = uniformly_exclude_misrecorded(load_instance(DATA, *previous, THRESHOLD))
    objective = Fitness(train)
    proposed, provenance = cached_suites(train, target)
    llm = [mask(train.n, suite).tolist() for suite in proposed]
    full_cost = float(train.new_runtime.sum())
    cap = .10 * full_cost
    locked = []
    print(f'Train {" → ".join(previous)} | Hold out {" → ".join(target)} | '
          f'{train.n} eligible configurations', flush=True)
    for seed in seeds:
        init_rng = random.Random(seed + 10000)
        common = [_random_suite(train.n, init_rng) for _ in range(POPULATION)]
        control_rng = random.Random(seed + 20000)
        matched = [mask(train.n, control_rng.sample(range(train.n), size)).tolist()
                   for size in SUITE_SIZES]
        populations = {
            'nsga2': common, 'llm8': llm + common[8:], 'matched8': matched + common[8:],
        }
        for method in methods:
            def progress(record):
                volume = front_volume(record['front'], full_cost)
                print(f'  {method:14} {record["evaluations"]:>3}/{budget} evaluations'
                      f' | front {len(record["front"]):>3} | training HV {volume:.3f}', flush=True)

            search = run_search(
                'nsga2' if method in populations else method, objective, train.n, budget, seed,
                population_size=POPULATION, mutation_rate=MUTATION,
                initial_population=populations.get(method), progress=progress if verbose else None,
            )
            selected = choose_point(search['front'], cap)
            locked.append({
                'target': '__'.join(target), 'training': '__'.join(previous),
                'method': method, 'seed': seed, 'evaluations': search['evaluations'],
                'training_regressions': objective.regression_count, 'eligible': train.n,
                'training_recall': selected['recall'], 'training_cost_fraction': selected['cost'] / full_cost,
                'within_training_cap': selected['cost'] <= cap,
                'indices': selected['suite'], 'size': len(selected['suite']),
                'search_seconds': search['elapsed_seconds'],
                'history': [{'evaluations': step['evaluations'],
                             'hypervolume': front_volume(step['front'], full_cost)}
                            for step in search['history']],
            })

    # Target measurements enter the evaluator only after all suite IDs are locked.
    future = uniformly_exclude_misrecorded(load_instance(DATA, *target, THRESHOLD))
    if train.configuration_ids != future.configuration_ids:
        raise ValueError(f'Eligible configuration identities changed for {target}')
    oracle = Fitness(future)
    actual_cost = float(future.new_runtime.sum())
    for row in locked:
        selected = row.pop('indices')
        measured = oracle(mask(future.n, selected))
        row.update(
            selected_ids=[train.configuration_ids[i] for i in selected],
            target_regressions=oracle.regression_count,
            detected=int(oracle.regressions[selected].sum()),
            recall=measured['recall'] if oracle.regression_count else None,
            severity_recall=measured['severity_recall'] if oracle.regression_count else None,
            coverage=measured['coverage'], cost_fraction=measured['cost'] / actual_cost,
        )
        if verbose:
            print(f'  {row["method"]:14} selected {row["size"]:>3} tests; '
                  f'caught {row["detected"]}/{row["target_regressions"]}; '
                  f'coverage {row["coverage"]:.1%}; target cost {row["cost_fraction"]:.1%}', flush=True)
    return locked, provenance


def paired_sign_test(differences):
    """Two-sided exact binomial test, conditional on non-tied pairs."""
    wins = sum(value > 0 for value in differences)
    losses = sum(value < 0 for value in differences)
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return wins, losses, len(differences) - n, p


def summaries(rows):
    summary, comparisons = [], []
    for target in dict.fromkeys(row['target'] for row in rows):
        groups = {
            method: {row['seed']: row for row in rows if row['target'] == target and row['method'] == method}
            for method in METHODS
        }
        for method, group in groups.items():
            if not group:
                continue
            records = list(group.values())
            recalls = [row['recall'] for row in records if row['recall'] is not None]
            summary.append({
                'target': target, 'method': method, 'runs': len(records),
                'target_regressions': records[0]['target_regressions'],
                'median_recall': median(recalls) if recalls else None,
                'median_coverage': median(row['coverage'] for row in records),
                'median_cost_fraction': median(row['cost_fraction'] for row in records),
                'median_final_hv': median(row['history'][-1]['hypervolume'] for row in records),
                'median_search_seconds': median(row['search_seconds'] for row in records),
            })
        for first, second in [('nsga2', 'random'), ('nsga2', 'sampled_greedy'),
                              ('llm8', 'nsga2'), ('llm8', 'matched8')]:
            a, b = groups[first], groups[second]
            differences = [a[s]['recall'] - b[s]['recall'] for s in sorted(a.keys() & b.keys())
                           if a[s]['recall'] is not None and b[s]['recall'] is not None]
            if differences:
                wins, losses, ties, p = paired_sign_test(differences)
                comparisons.append({
                    'target': target, 'first': first, 'second': second, 'wins': wins,
                    'losses': losses, 'ties': ties, 'median_paired_difference': median(differences),
                    'p_raw': p,
                })
    adjusted = 0.0
    for index, comparison in enumerate(sorted(comparisons, key=lambda row: row['p_raw'])):
        adjusted = max(adjusted, min(1, comparison['p_raw'] * (len(comparisons) - index)))
        comparison['p_holm'] = adjusted
    return summary, comparisons


def write_csv(path, records):
    if records:
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['demo', 'study'])
    parser.add_argument('--output', type=Path, required=True, help='New directory for results')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory to preserve existing results')
    demo = args.action == 'demo'
    pairs = available_pairs(DATA)
    rows, caches = [], {}
    for target in TARGETS[:1] if demo else TARGETS:
        previous = pairs[pairs.index(target) - 1]
        runs, provenance = run_transition(target, previous, [501] if demo else SEEDS,
                                          ('nsga2', 'llm8') if demo else METHODS,
                                          120 if demo else BUDGET, verbose=demo)
        rows.extend(runs)
        caches['__'.join(target)] = provenance
        print(f'Completed {len(runs)} searches for {" → ".join(target)}', flush=True)
    args.output.mkdir(parents=True)
    (args.output / 'runs.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
    (args.output / 'design.json').write_text(json.dumps({
        'threshold': THRESHOLD, 'mutation_rate': MUTATION, 'population': POPULATION,
        'prior_cost_cap': .10, 'random_initialization_seed_offset': 10000,
        'matched_seed_offset': 20000, 'llm_caches': caches,
        'budget': 120 if demo else BUDGET, 'seeds': [501] if demo else list(SEEDS),
    }, indent=2))
    summary, comparisons = summaries(rows)
    write_csv(args.output / 'summary.csv', summary)
    if not demo:
        write_csv(args.output / 'comparisons.csv', comparisons)
    print(f'Saved {len(rows)} searches to {args.output}', flush=True)


if __name__ == '__main__':
    main()
