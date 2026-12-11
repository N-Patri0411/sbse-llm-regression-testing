"""Independently audit the complete corrected LLM8 study and selected suites."""
import argparse
import collections
import json
import math
from pathlib import Path

from experiments.abstract_aligned_study import common_genome, filtered, pair_id, score_holdout
from experiments.llm8_comparison import DATA_DIR, LLM_SUITE_IDS, METHODS, POOL_DIR, THRESHOLD
from vp8sbse.data import available_pairs, load_instance
from vp8sbse.fitness import Fitness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--legacy', type=Path)
    parser.add_argument('--write', type=Path, help='Optionally save this verification report as JSON')
    args = parser.parse_args()
    pairs = available_pairs(DATA_DIR)
    transitions = {pair_id(target): (train, target) for train, target in zip(pairs, pairs[1:])}
    records = [json.loads(path.read_text(encoding='utf8')) for path in sorted((args.results / 'runs').glob('*.json'))]
    errors = []
    seen = set()
    changed = 0
    target_cache = {}
    pool_cache = {}
    for record in records:
        key = (record['instance'], record['method'], record['seed'])
        if key in seen:
            errors.append(f'duplicate: {key}')
        seen.add(key)
        instance, method, seed = key
        if instance not in transitions or method not in METHODS or seed not in range(201, 231):
            errors.append(f'unexpected key: {key}')
            continue
        train_pair, target_pair = transitions[instance]
        if record['training_pair'] != pair_id(train_pair) or record['evaluations'] != 640 or record['budget'] != 640:
            errors.append(f'transition or budget mismatch: {key}')
        if record.get('llm_pool_file', '').replace('\\', '/') != f'results/llm_population_study/llm_pools/{instance}.json':
            errors.append(f'LLM cache path mismatch: {key}')
        if instance not in pool_cache:
            pool = json.loads((POOL_DIR / f'{instance}.json').read_text(encoding='utf8'))
            selected = [next(s for s in pool['suites'] if int(s['suite_number']) == i) for i in LLM_SUITE_IDS]
            pool_cache[instance] = (pool, [len(s['indices']) for s in selected])
        pool, sizes = pool_cache[instance]
        if pool['target_pair'] != instance or record.get('llm_pool_model') != pool.get('model') or record.get('llm_pool_candidate_count') != pool.get('candidate_count'):
            errors.append(f'LLM cache metadata mismatch: {key}')
        if method in ('llm8_nsga2', 'interactive_llm8_nsga2') and (tuple(record['llm_suite_ids']) != LLM_SUITE_IDS or record['llm_suite_sizes'] != sizes):
            errors.append(f'LLM suite ids or sizes mismatch: {key}')
        if instance not in target_cache:
            train = filtered(load_instance(DATA_DIR, *train_pair, THRESHOLD))
            target = filtered(load_instance(DATA_DIR, *target_pair, THRESHOLD))
            train, target, _, _ = common_genome(train, target)
            target_cache[instance] = (target, Fitness(target), {name: i for i, name in enumerate(target.configuration_ids)})
        target, fitness, index = target_cache[instance]
        ids = record['selected_suite_ids']
        if not ids or len(ids) != len(set(ids)) or any(name not in index for name in ids):
            errors.append(f'invalid suite ids: {key}')
            continue
        actual = score_holdout([index[name] for name in ids], fitness, target)
        expected = record['selected_heldout']
        for metric in ('recall', 'severity_recall', 'detection_score', 'coverage', 'cost', 'cost_fraction'):
            a, b = actual.get(metric), expected.get(metric)
            if (a is None) != (b is None) or (a is not None and not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)):
                errors.append(f'{metric} mismatch: {key}')
        if args.legacy:
            oldpath = args.legacy / 'runs' / f'{instance}_{method}_s{seed}.json'
            if oldpath.exists():
                old = json.loads(oldpath.read_text(encoding='utf8'))
                if not math.isclose(record['final_front_hv'], old['final_front_hv'], rel_tol=1e-10, abs_tol=1e-10):
                    changed += 1
    expected = {(instance, method, seed) for instance in transitions for method in METHODS for seed in range(201, 231)}
    missing = expected - seen
    if missing:
        errors.append(f'missing {len(missing)} expected runs')
    result = {'records': len(records), 'expected_records': len(expected), 'transitions': len(transitions),
              'methods': list(METHODS), 'seeds': [201, 230], 'budget': 640,
              'legacy_training_hv_differences': changed if args.legacy else None,
              'error_count': len(errors), 'errors': errors[:30]}
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
