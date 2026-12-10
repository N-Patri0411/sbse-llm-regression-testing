"""Recompute published tests, A12, and Holm adjustments from run records."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon


def read_csv(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def holm(p):
    ordered = sorted(enumerate(p), key=lambda x: x[1])
    adjusted, previous = [0.0] * len(p), 0.0
    for rank, (index, value) in enumerate(ordered):
        previous = max(previous, min(1., value * (len(p) - rank)))
        adjusted[index] = previous
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    records = [json.loads(p.read_text(encoding='utf8')) for p in (args.directory/'runs').glob('*.json')]
    index = {(r['instance'], r['method'], r['seed']): r for r in records}
    errors = []
    for filename, front in [('front_quality_tests.csv', True), ('paired_tests.csv', False)]:
        rows = read_csv(args.directory/filename)
        families = defaultdict(list)
        for i, row in enumerate(rows):
            left, right = row['comparison'].split(' vs ')
            a, b = [], []
            for seed in range(201, 231):
                x = index.get((row['transition'], left, seed))
                y = index.get((row['transition'], right, seed))
                if not x or not y:
                    continue
                if front:
                    u, v = x['final_front_hv'], y['final_front_hv']
                else:
                    u, v = x['selected_heldout'].get(row['metric']), y['selected_heldout'].get(row['metric'])
                if u is not None and v is not None:
                    a.append(u); b.append(v)
            test = row['test']
            if test == 'Mann-Whitney U' and len(set(a + b)) == 1:
                p = 1.
            elif test == 'Mann-Whitney U':
                p = float(mannwhitneyu(a, b, alternative='two-sided').pvalue)
            elif all(x == y for x, y in zip(a, b)):
                p = 1.
            else:
                p = float(wilcoxon(a, b, alternative='two-sided', method='auto').pvalue)
            effect = float(np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b]))
            p_column = 'p_value'
            effect_column = 'A12_higher_is_better' if front else 'A12_greater'
            if not math.isclose(p, float(row[p_column]), abs_tol=1e-12) or not math.isclose(effect, float(row[effect_column]), abs_tol=1e-12):
                errors.append(f'{filename}: p or A12 mismatch in row {i+2}')
            family = row['comparison'] if front else (row['comparison'], row['metric'])
            families[family].append(i)
        global_col = 'p_holm_global_all_front_tests' if front else 'p_holm_global_all_tests'
        within_col = 'p_holm_within_comparison_across_transitions' if front else 'p_holm_within_contrast_metric_family'
        raw = [float(row['p_value']) for row in rows]
        for i, value in enumerate(holm(raw)):
            if not math.isclose(value, float(rows[i][global_col]), abs_tol=1e-12):
                errors.append(f'{filename}: global Holm mismatch in row {i+2}')
        for indices in families.values():
            for i, value in zip(indices, holm([raw[j] for j in indices])):
                if not math.isclose(value, float(rows[i][within_col]), abs_tol=1e-12):
                    errors.append(f'{filename}: within-family Holm mismatch in row {i+2}')
        print(f'{filename}: checked {len(rows)} rows')
    print(f'errors: {len(errors)}')
    if errors:
        print('\n'.join(errors[:20])); raise SystemExit(1)


if __name__ == '__main__':
    main()
