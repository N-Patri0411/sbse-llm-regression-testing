"""Run or analyze the VP8 comparison using cached or live LLM starting suites."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

from experiments.abstract_aligned_study import (
    common_genome, filtered, pair_id, preference_profile, choose_point,
    score_holdout, safe_metrics,
)
from vp8sbse.analysis import hypervolume
from vp8sbse.data import available_pairs, load_instance
from vp8sbse.fitness import Fitness
from vp8sbse.search import _random_suite, run_search
from vp8sbse.preferences import PROFILES, get_profile
from vp8sbse.llm import generate_study_pool

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / 'results/llm_population_study/llm_pools'
DATA_DIR = ROOT / 'data/VP8'
LLM_SUITE_IDS = (1, 6, 11, 16, 21, 26, 31, 36)
METHODS = ('random_search', 'coverage_greedy', 'nsga2', 'llm8_nsga2',
           'interactive_llm8_nsga2', 'matched_random8_nsga2')
SEEDS = list(range(201, 231))
POPULATION, BUDGET, MUTATION, THRESHOLD = 40, 640, .0004, .05
PREFERENCE = dict(PROFILES['balanced'])


def load_llm_suites(path: Path, target_pair, training, target):
    pool = json.loads(path.read_text(encoding='utf8'))
    if pool['target_pair'] != pair_id(target_pair):
        raise ValueError(f'Wrong LLM cache for {target_pair}: {path}')
    expected = (training.n, target.n)
    if training.configuration_ids != target.configuration_ids:
        raise ValueError(f'Configuration identities differ between training and heldout: {target_pair}')
    if int(pool['candidate_count']) != training.n:
        raise ValueError(f'Pool universe count {pool["candidate_count"]} != eligible count {training.n}')
    # The cached full-pool generator recorded prompts, with batch_start marking
    # the 8 independently generated response batches. Pick the first suite in
    # each batch, deterministically, rather than selecting by measured fitness.
    chosen = []
    for suite_number in LLM_SUITE_IDS:
        record = next((s for s in pool['suites'] if int(s['suite_number']) == suite_number), None)
        if record is None:
            raise ValueError(f'Missing cached suite {suite_number} in {path}')
        indices = record['indices']
        if not indices or len(indices) != len(set(indices)) or any(type(i) is not int or not 0 <= i < training.n for i in indices):
            raise ValueError(f'Invalid indices in cached suite {suite_number}: {path}')
        if 'config_ids' in record and record['config_ids'] != [training.configuration_ids[i] for i in indices]:
            raise ValueError(f'Configuration IDs do not match indices in suite {suite_number}: {path}')
        bits = [0] * training.n
        for i in indices:
            bits[i] = 1
        chosen.append({'suite_number': suite_number, 'profile': record.get('profile'),
                       'indices': indices, 'bits': bits, 'size': len(indices)})
    return chosen, pool


def volume(front, full_cost):
    if front and all(p['detection_score'] is None for p in front):
        # With no historical regressions, detection is undefined: measure the
        # coverage/cost area instead of adding a meaningless third dimension.
        points = sorted((1 - p['coverage'], p['cost'] / full_cost) for p in front)
        area, best_cost, previous_x = 0.0, 1.01, 0.0
        for x, cost in points:
            if x > 1.01 or cost > 1.01:
                continue
            area += (x - previous_x) * (1.01 - best_cost)
            previous_x = x
            best_cost = min(best_cost, cost)
        return area + (1.01 - previous_x) * (1.01 - best_cost)
    return hypervolume([(1 - (p['detection_score'] or 0), 1 - p['coverage'], p['cost'] / full_cost)
                        for p in front])


def run_one(method, seed, training, target, llm, pref, budget, verbose=False,
            population_size=POPULATION, mutation_rate=MUTATION):
    n = training.n
    rng_common = random.Random(f'common|{pair_id(target.pair)}|{seed}')
    common = [_random_suite(n, rng_common) for _ in range(population_size)]
    llm_bits = [s['bits'] for s in llm]
    rng_matched = random.Random(f'matched|{pair_id(target.pair)}|{seed}')
    # Match the LLM seeds' cardinalities, but draw from the full eligible
    # configuration universe. Restricting the control to the union of LLM
    # picks would leak model-selected candidates into the random baseline.
    pool_candidates = list(range(n))
    matched = []
    for suite in llm:
        size = suite['size']
        available = pool_candidates if len(pool_candidates) >= size else list(range(n))
        indices = rng_matched.sample(available, size)
        bits = [0] * n
        for i in indices:
            bits[i] = 1
        matched.append(bits)
    initial = {
        'nsga2': common,
        'llm8_nsga2': llm_bits + common[8:],
        'interactive_llm8_nsga2': llm_bits + common[8:],
        'matched_random8_nsga2': matched + common[8:],
    }
    search_methods = {'random_search': 'random', 'coverage_greedy': 'sampled_greedy'}
    method_key = search_methods.get(method, 'nsga2')
    objective = Fitness(training)
    full_cost = float(training.new_runtime.sum())
    preference = {**pref, 'max_cost': full_cost * pref['max_cost_fraction']}
    if method == 'interactive_llm8_nsga2':
        # The shared engine invokes review at exactly half the objective budget.
        review = lambda front: dict(preference)
        active_preference = None
    else:
        review, active_preference = None, None

    first_seed_metrics = []
    if method in ('llm8_nsga2', 'interactive_llm8_nsga2'):
        def capture_llm_initial(candidate, evaluation):
            if evaluation <= len(llm):
                first_seed_metrics.append({k: candidate.get(k) for k in
                    ('recall','severity_recall','detection_score','coverage','cost','severity')})
    else:
        capture_llm_initial = None

    def progress(record):
        if verbose:
            print(f'  {method:24s} eval={record["evaluations"]:3d}/{budget} '
                  f'front={len(record["front"]):3d} HV{2 if objective.regression_count == 0 else 3}D='
                  f'{volume(record["front"], full_cost):.6f}', flush=True)

    started = time.perf_counter()
    search = run_search('interactive' if method == 'interactive_llm8_nsga2' else method_key,
                        objective, n, budget, int(seed), population_size=population_size,
                        mutation_rate=mutation_rate, initial_population=initial.get(method),
                        preference=active_preference, review=review,
                        on_evaluation=capture_llm_initial,
                        progress=progress if verbose else None)
    elapsed = time.perf_counter() - started
    # Initial LLM fitness values come from the same charged evaluations as the
    # other initial population members, preserving the shared evaluation budget.
    test = Fitness(target)
    for point in search['front']:
        point['heldout'] = score_holdout(point['suite'], test, target)
        point['suite_ids'] = [training.configuration_ids[i] for i in point['suite']]
    chosen = choose_point(search['front'], preference)
    # Search candidates store configuration indices, not a binary mask.
    selected_suite_idx = list(chosen['suite'])
    selected_target = score_holdout(selected_suite_idx, test, target)
    history = [{'evaluations': h['evaluations'], 'hv': volume(h['front'], full_cost),
                'front_size': len(h['front'])} for h in search['history']]
    rec = {
        'instance': pair_id(target.pair), 'training_pair': pair_id(training.pair),
        'method': method, 'seed': int(seed), 'evaluations': search['evaluations'],
        'budget': int(budget), 'population_size': population_size, 'mutation_rate': mutation_rate,
        'threshold': getattr(training, 'regression_threshold', THRESHOLD), 'search_seconds': elapsed,
        'training_regressions': objective.regression_count, 'heldout_regressions': test.regression_count,
        'hypervolume_dimensions': 3 if objective.regression_count else 2,
        'final_front_hv': volume(search['front'], full_cost), 'final_front_size': len(search['front']),
        'selected_train': {k: chosen.get(k) for k in ('detection_score','recall','severity_recall','coverage','cost')},
        'selected_heldout': selected_target,
        'history': history,
        'midpoint_front': search.get('review', {}).get('front') if search.get('review') else None,
        'review_at_evaluation': search.get('review', {}).get('evaluations') if search.get('review') else None,
        'preference': preference if method == 'interactive_llm8_nsga2' else None,
        'llm_suite_ids': LLM_SUITE_IDS if method in ('llm8_nsga2','interactive_llm8_nsga2') else None,
        'llm_suite_sizes': [s['size'] for s in llm] if method in ('llm8_nsga2','interactive_llm8_nsga2') else None,
        'llm_initial_training': first_seed_metrics if method in ('llm8_nsga2','interactive_llm8_nsga2') else None,
        'selected_suite_ids': [training.configuration_ids[i] for i in selected_suite_idx],
    }
    return rec


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    out = [1.] * len(pvalues)
    running = 0.
    for rank, idx in enumerate(order):
        running = max(running, min(1., pvalues[idx] * (len(order) - rank)))
        out[idx] = running
    return out


def a12(a, b):
    # Probability a metric sampled from a is greater than one from b (ties half).
    return sum(1. if x > y else .5 if x == y else 0. for x in a for y in b) / (len(a) * len(b))


def write_csv(path, records):
    if records:
        with path.open('w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
            w.writeheader(); w.writerows(records)


def analyze(rows, out):
    summary, per_transition, tests = [], [], []
    metrics = ('recall', 'coverage', 'cost_fraction', 'severity_recall')
    chronological = {pair_id(p): i for i, p in enumerate(available_pairs(DATA_DIR))}
    ordered_pairs = sorted({r['instance'] for r in rows}, key=lambda p: chronological.get(p, len(chronological)))
    for pair in ordered_pairs:
        groups = {m: [r for r in rows if r['instance'] == pair and r['method'] == m] for m in METHODS}
        for method, group in groups.items():
            if not group: continue
            for metric in metrics:
                vals = [r['selected_heldout'].get(metric) for r in group
                        if r['selected_heldout'].get(metric) is not None]
                if vals:
                    summary.append({'transition': pair, 'method': method, 'metric': metric,
                                    'n': len(vals), 'median': median(vals),
                                    'q1': float(np.quantile(vals,.25)), 'q3': float(np.quantile(vals,.75))})
        for left, right in [('llm8_nsga2','nsga2'),('interactive_llm8_nsga2','llm8_nsga2'),
                            ('llm8_nsga2','matched_random8_nsga2'),('nsga2','random_search'),
                            ('nsga2','coverage_greedy')]:
            lm = {r['seed']: r for r in groups[left]}; rm = {r['seed']: r for r in groups[right]}
            for metric in metrics:
                pairs = [(lm[s]['selected_heldout'].get(metric),rm[s]['selected_heldout'].get(metric))
                         for s in sorted(lm.keys() & rm.keys())]
                pairs = [(a,b) for a,b in pairs if a is not None and b is not None]
                if not pairs: continue
                a,b = map(list,zip(*pairs))
                # SciPy returns NaN (and warns) when every paired difference is
                # zero. Record this as p=1: the samples provide no evidence of
                # a difference, and keep the tie count explicit below.
                independent = left == 'nsga2' and right in ('random_search', 'coverage_greedy')
                if independent and len(set(a + b)) == 1:
                    stat = type('Stat',(),{'statistic':len(a)*len(b)/2,'pvalue':1.})()
                    test_name = 'Mann-Whitney U'
                elif independent:
                    stat = mannwhitneyu(a, b, alternative='two-sided')
                    test_name = 'Mann-Whitney U'
                elif all(x == y for x, y in pairs):
                    stat = type('Stat',(),{'statistic':0.,'pvalue':1.})()
                    test_name = 'Wilcoxon signed-rank'
                else:
                    try: stat = wilcoxon(a,b,alternative='two-sided',method='auto')
                    except ValueError: stat = type('Stat',(),{'statistic':0.,'pvalue':1.})()
                    test_name = 'Wilcoxon signed-rank'
                per_transition.append({'transition':pair,'comparison':f'{left} vs {right}','metric':metric,
                    'n_pairs':len(a),'left_median':median(a),'right_median':median(b),
                    'median_paired_delta':median([x-y for x,y in pairs]),'wins':sum(x>y for x,y in pairs),
                    'losses':sum(x<y for x,y in pairs),'ties':sum(x==y for x,y in pairs),
                    'test':test_name,'p_value':float(stat.pvalue),'A12_greater':a12(a,b)})
    if per_transition:
        # Conservative sensitivity family across every transition × contrast ×
        # metric test in this CSV. This guards against selective emphasis across
        # both outcomes and algorithms, at the cost of lower power.
        global_adj = holm([r['p_value'] for r in per_transition])
        for r, p in zip(per_transition, global_adj):
            r['p_holm_global_all_tests'] = p
        # Planned family: for each named contrast and outcome, correct across
        # its eligible release transitions. This preserves transition-level
        # independence as the unit of cross-instance inference.
        families = {}
        for i, r in enumerate(per_transition):
            families.setdefault((r['comparison'], r['metric']), []).append(i)
        for r in per_transition:
            r['p_holm_within_contrast_metric_family'] = None
        for indices in families.values():
            adj=holm([per_transition[i]['p_value'] for i in indices])
            for i,p in zip(indices,adj):
                per_transition[i]['p_holm_within_contrast_metric_family']=p
    write_csv(out/'summary_long.csv',summary)
    write_csv(out/'paired_tests.csv',per_transition)
    # Keep optimization quality (training Pareto front) separate from the
    # held-out selected-suite scores above. Two-dimensional transitions have
    # no training regressions and are excluded from this 3-objective analysis.
    front_rows = []
    front_summary = []
    eligible_pairs = [pair for pair in ordered_pairs
                      if next(r['training_regressions'] for r in rows if r['instance']==pair)>0]
    for pair in eligible_pairs:
        groups = {m: [r for r in rows if r['instance']==pair and r['method']==m] for m in METHODS}
        for method, group in groups.items():
            vals=[r['final_front_hv'] for r in group if r.get('final_front_hv') is not None]
            if vals:
                front_summary.append({'transition':pair,'method':method,'n':len(vals),
                                      'median_hypervolume':median(vals),
                                      'q1':float(np.quantile(vals,.25)),
                                      'q3':float(np.quantile(vals,.75))})
        for left,right in [('nsga2','random_search'),('nsga2','coverage_greedy'),
                           ('llm8_nsga2','nsga2'),('interactive_llm8_nsga2','llm8_nsga2'),
                           ('matched_random8_nsga2','nsga2'),
                           ('llm8_nsga2','matched_random8_nsga2')]:
            lm={r['seed']:r for r in groups[left]}; rm={r['seed']:r for r in groups[right]}
            a=[lm[s]['final_front_hv'] for s in sorted(lm.keys() & rm.keys())]
            b=[rm[s]['final_front_hv'] for s in sorted(lm.keys() & rm.keys())]
            if len(a)<2 or len(b)<2:
                continue
            paired=left not in ('nsga2',) or right not in ('random_search','coverage_greedy')
            if paired:
                if all(x==y for x,y in zip(a,b)):
                    p=1.0; test='Wilcoxon signed-rank'
                else:
                    try: p=float(wilcoxon(a,b,alternative='two-sided',method='auto').pvalue)
                    except ValueError: p=1.0
                    test='Wilcoxon signed-rank'
            else:
                p=float(mannwhitneyu(a,b,alternative='two-sided',method='auto').pvalue)
                test='Mann-Whitney U'
            front_rows.append({'transition':pair,'comparison':f'{left} vs {right}',
                'n_left':len(a),'n_right':len(b),'left_median_hv':median(a),'right_median_hv':median(b),
                'median_difference':median([x-y for x,y in zip(a,b)]),
                'left_wins':sum(x>y for x,y in zip(a,b)),'right_wins':sum(x<y for x,y in zip(a,b)),
                'ties':sum(x==y for x,y in zip(a,b)),'test':test,'p_value':p,'A12_higher_is_better':a12(a,b)})
    if front_rows:
        fam={}
        for i,r in enumerate(front_rows): fam.setdefault(r['comparison'],[]).append(i)
        global_adj=holm([r['p_value'] for r in front_rows])
        for r,p in zip(front_rows,global_adj): r['p_holm_global_all_front_tests']=p
        for r in front_rows: r['p_holm_within_comparison_across_transitions']=None
        for indices in fam.values():
            adj=holm([front_rows[i]['p_value'] for i in indices])
            for i,p in zip(indices,adj): front_rows[i]['p_holm_within_comparison_across_transitions']=p
    write_csv(out/'front_quality_summary.csv',front_summary)
    write_csv(out/'front_quality_tests.csv',front_rows)
    # LLM wins table: one compact row per transition and metric, no graph dump.
    by_key={(r['transition'],r['method'],r['metric']):r for r in summary}
    wins=[]
    for pair in ordered_pairs:
        row={'transition':pair}
        for method in ('nsga2','llm8_nsga2','interactive_llm8_nsga2','matched_random8_nsga2'):
            for metric in ('recall','coverage','cost_fraction'):
                rec=by_key.get((pair,method,metric))
                row[f'{method}_{metric}']=rec['median'] if rec else None
        for metric in ('recall','coverage','cost_fraction'):
            vals={m:row.get(f'{m}_{metric}') for m in ('nsga2','llm8_nsga2','interactive_llm8_nsga2','matched_random8_nsga2')}
            valid={k:v for k,v in vals.items() if v is not None}
            # Lower cost is preferable; recall and coverage higher is preferable.
            if not valid:
                row[f'{metric}_best_method']='undefined'
                row[f'{metric}_tie_count']=None
            else:
                winner=min(valid,key=valid.get) if metric=='cost_fraction' else max(valid,key=valid.get)
                row[f'{metric}_best_method']=winner
                row[f'{metric}_tie_count']=sum(v==valid[winner] for v in valid.values())
        groups={m:{r['seed']:r['selected_heldout'].get(metric) for r in rows
                   if r['instance']==pair and r['method']==m}
                for m in ('nsga2','llm8_nsga2','interactive_llm8_nsga2','matched_random8_nsga2')}
        for metric in ('recall','coverage','cost_fraction'):
            comparisons=(('llm8_nsga2','nsga2','llm8_vs_nsga2'),
                         ('interactive_llm8_nsga2','llm8_nsga2','interactive_vs_llm8'),
                         ('llm8_nsga2','matched_random8_nsga2','llm8_vs_matched_random8'))
            for left,right,label in comparisons:
                pairs=[(groups[left][s],groups[right][s]) for s in sorted(groups[left].keys() & groups[right].keys())
                       if groups[left][s] is not None and groups[right][s] is not None]
                if metric=='cost_fraction': pairs=[(b,a) for a,b in pairs]  # lower cost is better
                row[f'{label}_{metric}_wins']=sum(a>b for a,b in pairs)
                row[f'{label}_{metric}_losses']=sum(a<b for a,b in pairs)
                row[f'{label}_{metric}_ties']=sum(a==b for a,b in pairs)
        wins.append(row)
    write_csv(out/'llm_wins_table.csv',wins)
    return summary,per_transition,wins


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'results/llm8_corrected_20261210')
    ap.add_argument('--max-transitions',type=int)
    ap.add_argument('--only-targets', nargs='+', help='Only these target pair IDs (for independent worker batches)')
    ap.add_argument('--max-runs',type=int)
    ap.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    ap.add_argument('--seeds',type=int,default=30,help='Number of stochastic seeds, starting at 201')
    ap.add_argument('--budget',type=int,default=BUDGET)
    ap.add_argument('--population',type=int,default=POPULATION)
    ap.add_argument('--mutation-rate',type=float,default=MUTATION)
    ap.add_argument('--threshold',type=float,default=THRESHOLD)
    ap.add_argument('--seed-source',choices=('cached','live'),default='cached',help='Use committed study suites or request new suites from the LLM')
    ap.add_argument('--model',help='Live model override; defaults to OPENAI_MODEL or gpt-6-luna')
    ap.add_argument('--preference',choices=('saved','default'),default='saved',help='Use the latest translated profile if present, or the balanced study default')
    ap.add_argument('--preference-file',type=Path,help='Read a translated preference profile from this JSON file')
    ap.add_argument('--verbose',action='store_true')
    ap.add_argument('--analyze-only',action='store_true')
    ap.add_argument('--overwrite',action='store_true',help='Recompute and replace records for the selected methods/seeds/transitions')
    args=ap.parse_args()
    if args.seeds < 1 or args.population < 8 or args.budget < args.population or not 0 <= args.mutation_rate <= 1 or args.threshold < 0:
        ap.error('Use seeds >= 1, population >= 8, budget >= population, mutation in [0,1], and threshold >= 0')
    if 'interactive_llm8_nsga2' in args.methods and args.budget < 2 * args.population:
        ap.error('Preference-guided search requires budget >= 2 * population so review occurs after initialization')
    out=args.output if args.output.is_absolute() else ROOT/args.output
    run_dir=out/'runs'; run_dir.mkdir(parents=True,exist_ok=True)
    if not args.analyze_only:
        if args.preference == 'default' and args.preference_file:
            ap.error('--preference-file cannot be combined with --preference default')
        if args.preference_file and not args.preference_file.is_file():
            ap.error(f'Preference file does not exist: {args.preference_file}')
        profile_name, profile = (('balanced', dict(PREFERENCE)) if args.preference == 'default'
                                 else get_profile(args.preference_file) if args.preference_file else get_profile())
        all_pairs=available_pairs(DATA_DIR); transitions=list(zip(all_pairs,all_pairs[1:]))
        if args.only_targets:
            wanted = set(args.only_targets)
            transitions = [(train, target) for train, target in transitions if pair_id(target) in wanted]
            found = {pair_id(target) for _, target in transitions}
            if found != wanted:
                ap.error(f'Unknown target pair IDs: {sorted(wanted - found)}')
        if args.max_transitions is not None: transitions=transitions[:args.max_transitions]
        selected_targets = {pair_id(target) for _, target in transitions}
        for existing_path in run_dir.glob('*.json'):
            old = json.loads(existing_path.read_text(encoding='utf8'))
            mismatched = (old.get('seed_source') != args.seed_source or old.get('preference_profile') != profile
                          or old.get('budget') != args.budget or old.get('population_size') != args.population
                          or old.get('mutation_rate') != args.mutation_rate or old.get('threshold') != args.threshold)
            selected = (old.get('instance') in selected_targets and old.get('method') in args.methods
                        and old.get('seed') in range(201, 201 + args.seeds))
            if args.seed_source == 'live' and args.overwrite and old.get('instance') in selected_targets and not selected:
                raise ValueError(f'Regenerating the live pool would mix it with {existing_path}; use a new output folder')
            if mismatched and not (args.overwrite and selected):
                raise ValueError(f'{existing_path} has different or unknown settings; use a new output folder')
        run_count=0
        manifest={'study':f'{args.seed_source} LLM initialization and NSGA-II comparison',
          'selection_rule':(f'first proposal from each cached batch, suite numbers {LLM_SUITE_IDS}; no target outcomes used'
                            if args.seed_source == 'cached' else 'eight suites from one validated live response; no target outcomes used'),
          'pool_context':('eligible configurations, prior-transition features, runtimes and relative changes; '
                          'held-out outcomes excluded'),
          'matched_random_control':'eight random suites sampled from the full eligible configuration universe, each exactly matching its paired LLM suite size',
          'methods':args.methods,'seeds':list(range(201,201+args.seeds)),'population_size':args.population,
          'evaluation_budget':args.budget,'evaluation_budget_includes_initial_population':True,
          'midpoint_interactive_review':args.budget//2,'preference':profile,'preference_name':profile_name,
          'seed_source':args.seed_source,'threshold':args.threshold,'mutation_rate':args.mutation_rate,
          'limitations':'30 seeds are stochastic search runs conditional on the cached LLM response pool, not 30 independent model calls.'}
        (out/'design.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
        for train_pair,target_pair in transitions:
            train_raw=filtered(load_instance(DATA_DIR,*train_pair,args.threshold))
            target_raw=filtered(load_instance(DATA_DIR,*target_pair,args.threshold))
            train,target,drop_train,drop_target=common_genome(train_raw,target_raw)
            pool_path=(POOL_DIR/f'{pair_id(target_pair)}.json' if args.seed_source == 'cached'
                       else out/'llm_inputs'/f'{pair_id(target_pair)}.json')
            if args.seed_source == 'live' and (args.overwrite or not pool_path.exists()):
                generate_study_pool(train, target_pair, pool_path, args.model)
            llm,pool=load_llm_suites(pool_path,target_pair,train,target)
            pool_sha = hashlib.sha256(pool_path.read_bytes()).hexdigest()
            if args.seed_source == 'live' and args.model and pool.get('model') != args.model:
                raise ValueError(f'{pool_path} was generated with {pool.get("model")}; use a fresh output or --overwrite')
            print(f'Target {pair_id(target_pair)} | training {pair_id(train_pair)} | '
                  f'{train.n} configs | training regressions {Fitness(train).regression_count} | '
                  f'LLM suite sizes {[s["size"] for s in llm]}',flush=True)
            for seed in range(201,201+args.seeds):
                for method in args.methods:
                    name=f'{pair_id(target_pair)}_{method}_s{seed}.json'; path=run_dir/name
                    if path.exists() and not args.overwrite:
                        existing = json.loads(path.read_text(encoding='utf8'))
                        if (existing.get('seed_source') != args.seed_source or existing.get('preference_profile') != profile
                            or existing.get('llm_pool_sha256') != pool_sha or existing.get('budget') != args.budget
                            or existing.get('population_size') != args.population or existing.get('mutation_rate') != args.mutation_rate
                            or existing.get('threshold') != args.threshold):
                            raise ValueError(f'{path} uses different or unknown settings; choose a new output or pass --overwrite')
                        continue
                    if args.max_runs is not None and run_count>=args.max_runs:
                        print(f'Pilot run cap reached at {run_count}; analyze completed runs.',flush=True)
                        rows=[json.loads(p.read_text(encoding='utf8')) for p in sorted(run_dir.glob('*.json'))]
                        analyze(rows,out); return
                    record=run_one(method,seed,train,target,llm,profile,args.budget,args.verbose,
                                   population_size=args.population,mutation_rate=args.mutation_rate)
                    try: pool_name=str(pool_path.relative_to(ROOT))
                    except ValueError: pool_name=str(pool_path)
                    record.update(llm_pool_model=pool.get('model'),llm_pool_file=pool_name,
                                  seed_source=args.seed_source,preference_name=profile_name,preference_profile=profile,
                                  llm_pool_sha256=pool_sha,
                                  llm_pool_candidate_count=pool.get('candidate_count'),
                                  excluded_to_transition_intersection={'training':drop_train,'target':drop_target},
                                  llm_prompt_context=pool.get('prompt_context'))
                    tmp=path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(record,separators=(',',':'),allow_nan=False),encoding='utf8'); tmp.replace(path)
                    run_count+=1
                    print(f'{run_count}: {pair_id(target_pair)} {method} seed={seed} evals={record["evaluations"]} '
                          f'R={record["selected_heldout"].get("recall")} Q={record["selected_heldout"]["coverage"]:.3f} '
                          f'C={record["selected_heldout"]["cost_fraction"]:.3f} t={record["search_seconds"]:.2f}s',flush=True)
        rows=[json.loads(p.read_text(encoding='utf8')) for p in sorted(run_dir.glob('*.json'))]
    else:
        rows=[json.loads(p.read_text(encoding='utf8')) for p in sorted(run_dir.glob('*.json'))]
    summary,tests,wins=analyze(rows,out)
    counts = {}
    for row in rows:
        key = f"{row['instance']}|{row['method']}"
        counts[key] = counts.get(key, 0) + 1
    budgets = sorted({r['budget'] for r in rows})
    (out/'run_manifest.json').write_text(json.dumps({'raw_runs':len(rows),'transitions':len({r['instance'] for r in rows}),
      'runs_per_method_per_transition':sorted(set(counts.values())), 'evaluation_budgets':budgets,
      'seeds': sorted({r['seed'] for r in rows}),
      'methods':sorted({r['method'] for r in rows}),'analysis_files':['summary_long.csv','paired_tests.csv','llm_wins_table.csv','front_quality_summary.csv','front_quality_tests.csv']},indent=2),encoding='utf8')
    design_path=out/'design.json'
    if design_path.exists():
        design=json.loads(design_path.read_text(encoding='utf8'))
    else:
        design={'study':'cached full-candidate LLM 8+32 population comparison'}
    design.update({'methods':sorted({r['method'] for r in rows}),
                   'seeds':sorted({r['seed'] for r in rows}), 'population_sizes':sorted({r['population_size'] for r in rows}),
                   'evaluation_budgets':budgets,'evaluation_budget_includes_initial_population':True,
                   'midpoint_interactive_review':sorted({r['budget']//2 for r in rows}),
                   'thresholds':sorted({r['threshold'] for r in rows}),
                   'mutation_rates':sorted({r['mutation_rate'] for r in rows}),
                   'selection_rule':design.get('selection_rule', f'first proposal from each cached batch, suite numbers {LLM_SUITE_IDS}; no target outcomes used'),
                   'pool_context':design.get('pool_context', 'historical prior-transition data; no held-out target outcomes'),
                   'matched_random_control':'eight random suites sampled from the full eligible configuration universe, each exactly matching its paired LLM suite size',
                   'preference':design.get('preference', PREFERENCE),
                   'limitations':'Search seeds measure stochasticity conditional on the LLM pool; they are not independent LLM responses.'})
    design_path.write_text(json.dumps(design,indent=2),encoding='utf8')
    print(f'Analyzed {len(rows)} raw runs across {len(wins)} transitions; results: {out}',flush=True)


if __name__=='__main__': main()
