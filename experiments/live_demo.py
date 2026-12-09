"""Live demo for the presentation: run NSGA-II on one real VP8 transition and show convergence.

Usage (about 5 seconds per method):
    python -m experiments.live_demo                      # target v1.7.0 -> v1.8.0, NSGA-II then LLM-seeded
    python -m experiments.live_demo --target v1.5.0__v1.6.1 --seed 7 --methods nsga2

What it does, in the same order as the main study:
  1. Loads the training transition A->B (the one before the target) and the target B->C.
  2. Runs the search on A->B only, printing one log line per generation (40 evaluations).
  3. Picks one suite from the final Pareto front with the fixed preference
     (cost <= 10% of the full suite; then best 0.5*coverage + 0.5*cost saving).
  4. Only then opens B->C and reports how that locked suite does on the next release.
  5. Saves a convergence chart (training hypervolume per generation) to results/live_demo/.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vp8sbse.data import available_pairs, load_instance
from vp8sbse.fitness import Fitness
from vp8sbse.search import run_search
from experiments.abstract_aligned_study import (filtered, common_genome, load_llm_seed, preference_profile,
                                                choose_point, choose_detection_point, score_holdout, pair_id)
from experiments.analyze_abstract_aligned_study import hv, front_vectors

ROOT = Path(__file__).resolve().parents[1]
LABEL = {'nsga2': 'Standard NSGA-II (random start)', 'llm': 'LLM-seeded NSGA-II'}
COLOR = {'nsga2': '#245E9B', 'llm': '#00877D'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', default='v1.7.0__v1.8.0', help='held-out transition B__C')
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--budget', type=int, default=640)
    ap.add_argument('--methods', nargs='+', default=['nsga2', 'llm'], choices=['nsga2', 'llm'])
    ap.add_argument('--output', default='results/live_demo')
    a = ap.parse_args()
    cfg = json.loads((ROOT / 'experiments/abstract_aligned_main.json').read_text())
    pairs = available_pairs(ROOT / 'data/VP8')
    trans = {pair_id(b): (x, b) for x, b in zip(pairs, pairs[1:])}
    if a.target not in trans:
        raise SystemExit(f'--target must be one of: {", ".join(trans)}')
    tr_pair, tg_pair = trans[a.target]
    train, target, _, _ = common_genome(filtered(load_instance(ROOT / 'data/VP8', *tr_pair, .05)),
                                        filtered(load_instance(ROOT / 'data/VP8', *tg_pair, .05)))
    trfit, tefit = Fitness(train), Fitness(target)
    scale = float(train.new_runtime.sum()); hasreg = bool(trfit.regression_count)
    pref = preference_profile(train, cfg['preference'])
    print(f'Search on {pair_id(tr_pair)}  |  score on {a.target} afterwards')
    print(f'{train.n} eligible configurations -> 2^{train.n} possible suites; '
          f'{trfit.regression_count} training regressions (>5% slower), {trfit.pair_count} feature-value pairs\n')
    out = ROOT / a.output; out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
    for m in a.methods:
        seeds = None
        if m == 'llm':
            bits, _, _ = load_llm_seed(ROOT / 'results/abstract_aligned_study/llm_pools' / f'{a.target}.json',
                                       train, target, int(cfg['llm_seed_suite_number']))
            seeds = [bits]
            print(f'LLM seed suite: {sum(bits)} configurations, placed in slot 1 of the 40-suite population')
        print(f'== {LABEL[m]}  (population 40, budget {a.budget}, mutation {cfg["mutation_rate"]}, seed {a.seed})')
        print(f'{"gen":>4} {"evals":>6} {"front":>6} {"HV":>7} {"best R":>7} {"best Q":>7} {"min cost%":>9}')
        xs, ys = [], []

        def progress(rec):
            f = rec['front']; h = hv(front_vectors(f, hasreg, scale))
            xs.append(rec['evaluations']); ys.append(h)
            r = max((p['recall'] for p in f if p['recall'] == p['recall']), default=float('nan'))
            print(f'{len(xs):>4} {rec["evaluations"]:>6} {len(f):>6} {h:>7.4f} {r:>7.3f} '
                  f'{max(p["coverage"] for p in f):>7.3f} {100 * min(p["cost"] for p in f) / scale:>8.2f}%', flush=True)

        res = run_search('seeded' if m == 'llm' else 'nsga2', trfit, train.n, a.budget, a.seed, population_size=40,
                         mutation_rate=float(cfg['mutation_rate']), seed_suites=seeds, progress=progress)
        ax.plot(xs, ys, marker='o', label=LABEL[m], color=COLOR[m])
        print(f'Final Pareto front: {len(res["front"])} suites; search time {res["elapsed_seconds"]:.2f}s. Suite locked; now opening {a.target}:')
        for rule, pick in (('coverage+cost rule', choose_point(res['front'], pref)),
                           ('detection rule', choose_detection_point(res['front'], pref))):
            held = score_holdout(pick['suite'], tefit, target)
            rec_txt = 'n/a (no regressions)' if held['recall'] is None else f'{held["recall"]:.3f} ({round(held["recall"] * tefit.regression_count)}/{tefit.regression_count})'
            det = pick.get('detection_score')
            print(f'  {rule:18s}: {len(pick["suite"]):3d} configs | training cost {100 * pick["cost"] / scale:5.2f}%, '
                  f'detection {det if det is None else round(det, 3)}, coverage {pick["coverage"]:.3f} | '
                  f'next release recall {rec_txt}, coverage {held["coverage"]:.3f}, cost {100 * held["cost_fraction"]:.2f}%')
        print()
    ax.set(xlabel='Objective evaluations', ylabel='Training hypervolume (higher is better)',
           title=f'Live run: {pair_id(tr_pair)}, seed {a.seed}')
    ax.grid(alpha=.25); ax.legend(frameon=False)
    png = out / f'convergence_{a.target}_s{a.seed}.png'; fig.savefig(png, dpi=150)
    print(f'Convergence chart saved to {png.relative_to(ROOT) if png.is_relative_to(ROOT) else png}')


if __name__ == '__main__':
    main()
