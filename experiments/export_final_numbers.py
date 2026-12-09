"""Collect the headline numbers of the abstract-aligned study into one JSON file.

The report and the slide deck both read results/abstract_aligned_study/final_numbers.json,
so every number they quote comes from the saved runs. Run after the analysis script:
    python -m experiments.analyze_abstract_aligned_study --input results/abstract_aligned_study/main --input results/abstract_aligned_study/sensitivity --output results/abstract_aligned_study/analysis
    python -m experiments.export_final_numbers
"""
from __future__ import annotations
import csv, json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'results/abstract_aligned_study'
A = S / 'analysis'
METHODS = ['random_search', 'coverage_greedy', 'nsga2', 'matched_random_seed_nsga2', 'llm_seed_nsga2', 'interactive_llm_nsga2']
CONTRASTS = [('nsga2', 'random_search'), ('nsga2', 'coverage_greedy'), ('llm_seed_nsga2', 'nsga2'),
             ('llm_seed_nsga2', 'matched_random_seed_nsga2'), ('interactive_llm_nsga2', 'llm_seed_nsga2')]


def rows(name):
    with open(A / name, newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


def num(x):
    return None if x in (None, '', 'None') else float(x)


def main():
    metrics = [r for r in rows('run_metrics.csv') if float(r['threshold']) == .05]
    comps = [r for r in rows('comparisons.csv') if float(r['threshold']) == .05]
    trans = [r for r in rows('transition_summary.csv') if float(r['threshold']) == .05]
    conv = rows('convergence_summary.csv')
    out = {'methods': METHODS}
    # Expected recall of a uniformly random suite of the same size as the chosen one (chance level).
    chance = defaultdict(list)
    for f in (S / 'main/runs').glob('*.json'):
        d = json.loads(f.read_text())
        if d['heldout_regressions'] == 0:
            continue
        for key, sel in (('pref', 'selected_suite'), ('det', 'selected_detection_suite')):
            chance[(d['method'], key, d['instance'])].append(len(d[sel]['suite']) / d['heldout_eligible_configurations'])
    by_m = defaultdict(lambda: defaultdict(list))
    for r in trans:
        for k, v in r.items():
            if k.endswith('_median') and num(v) is not None:
                by_m[r['method']][k[:-7]].append(num(v))
    summary = {}
    for m in METHODS:
        d = by_m[m]
        summary[m] = {k: (median(v) if v else None) for k, v in d.items()}
        summary[m]['n_hv3'] = len(d.get('hypervolume_3d', [])); summary[m]['n_hv2'] = len(d.get('hypervolume_2d', []))
        summary[m]['n_recall'] = len(d.get('target_recall', []))
        for key in ('pref', 'det'):
            per_t = [median(v) for (mm, kk, t), v in chance.items() if mm == m and kk == key]
            summary[m][f'chance_recall_{key}'] = median(per_t) if per_t else None
        summary[m]['search_seconds'] = median(num(r['search_seconds']) for r in metrics if r['method'] == m)
    out['summary'] = summary
    # Per-transition wins: how many transitions each contrast is Holm-significant, and in which direction.
    con = {}
    for a, b in CONTRASTS:
        for metric in ('hypervolume', 'target_recall', 'det_target_recall', 'target_cost_fraction', 'det_target_cost_fraction', 'target_coverage'):
            rs = [r for r in comps if r['metric'] == metric and {r['first'], r['second']} == {a, b}]
            if not rs:
                continue
            better = worse = 0; a12 = []
            for r in rs:
                x = num(r['a12_first_better']); x = x if r['first'] == a else 1 - x
                a12.append(x)
                if num(r['p_holm']) is not None and num(r['p_holm']) < .05:
                    better += x > .5; worse += x < .5
            con[f'{a}|{b}|{metric}'] = {'transitions': len(rs), 'holm_sig_better': int(better), 'holm_sig_worse': int(worse),
                                       'a12_median': median(a12), 'a12_above_half': int(sum(v > .5 for v in a12)),
                                       'test': rs[0]['test']}
    out['contrasts'] = con
    # Per-transition table for the main methods.
    table = defaultdict(dict)
    for r in trans:
        table[r['instance']][r['method']] = {k: num(r.get(k + '_median')) for k in
                                             ('hypervolume', 'target_recall', 'det_target_recall', 'target_cost_fraction',
                                              'det_target_cost_fraction', 'target_coverage')}
        table[r['instance']]['training_regressions'] = int(r['training_regressions'])
        table[r['instance']]['heldout_regressions'] = int(r['heldout_regressions'])
    out['per_transition'] = table
    out['convergence'] = {m: [(int(r['evaluations']), num(r['median_transition_curve_hv'])) for r in conv if r['method'] == m] for m in METHODS}
    # LLM seed facts.
    pools = [json.loads(p.read_text()) for p in sorted((S / 'llm_pools').glob('*.json'))]
    out['llm'] = {'model': pools[0]['model'], 'pools': len(pools), 'candidates': pools[0]['candidate_count'],
                  'suite1_sizes': [len(p['suites'][0]['config_ids']) for p in pools]}
    sens = [r for r in rows('transition_summary.csv') if float(r['threshold']) != .05]
    out['sensitivity'] = [{k: r[k] for k in ('instance', 'threshold', 'method', 'hypervolume_median', 'target_recall_median',
                                             'det_target_recall_median', 'training_regressions', 'heldout_regressions')} for r in sens]
    out['run_counts'] = {'main': len(list((S / 'main/runs').glob('*.json'))),
                         'sensitivity': len(list((S / 'sensitivity/runs').glob('*.json')))}
    out['landscape'] = json.loads((S / 'figures_extra/summary.json').read_text())
    (S / 'final_numbers.json').write_text(json.dumps(out, indent=1))
    for m in METHODS:
        s = summary[m]
        print(f"{m:28s} HV3={s.get('hypervolume_3d')!s:.6} HV2={s.get('hypervolume_2d')!s:.6} R_pref={s.get('target_recall')!s:.6} "
              f"R_det={s.get('det_target_recall')!s:.6} chance_det={s.get('chance_recall_det')!s:.6} cost_det={s.get('det_target_cost_fraction')!s:.6}")
    for k, v in con.items():
        print(k, v)


if __name__ == '__main__':
    main()
