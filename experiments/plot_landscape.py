"""Figures that explain the fitness landscape and why held-out recall is hard.

1. landscape_random_suites.png: for one training transition, 4,000 random suites of
   log-uniform size. Coverage saturates after a handful of configurations (plateau),
   while recall grows roughly with suite size and therefore with cost (conflict).
2. regression_persistence.png: for every chronological transition, how many
   configurations regressed in training (A->B), in the target (B->C), and in both,
   plus the correlation of runtime changes between the two transitions.
"""
from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vp8sbse.data import available_pairs, load_instance
from vp8sbse.fitness import Fitness
from vp8sbse.search import _random_suite
from experiments.abstract_aligned_study import filtered, common_genome, pair_id

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/abstract_aligned_study/figures_extra'


def landscape(pair=('v1.2.0', 'v1.3.0'), n=4000, seed=7):
    inst = filtered(load_instance(ROOT / 'data/VP8', *pair, .05)); fit = Fitness(inst)
    rng = random.Random(seed); full = float(inst.new_runtime.sum()); rows = []
    for _ in range(n):
        s = _random_suite(inst.n, rng); r = fit(s)
        rows.append((sum(s), r['coverage'], r['recall'], r['cost'] / full))
    a = np.array(rows)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    axs[0].scatter(a[:, 0], a[:, 1], s=6, alpha=.35, color='#245E9B', label='feature-pair coverage Q')
    axs[0].scatter(a[:, 0], a[:, 2], s=6, alpha=.35, color='#C2524E', label='regression recall R')
    axs[0].set(xscale='log', xlabel='Suite size (configurations, log scale)', ylabel='Objective value',
               title='Coverage plateaus early; recall needs many tests')
    axs[0].legend(frameon=False, markerscale=3, loc='center right'); axs[0].grid(alpha=.25)
    sc = axs[1].scatter(a[:, 3], a[:, 2], c=a[:, 1], s=6, cmap='viridis', alpha=.6)
    axs[1].set(xscale='log', xlabel='Suite cost / full-suite cost (log scale)', ylabel='Regression recall R',
               title='Recall vs cost: a direct trade-off')
    fig.colorbar(sc, ax=axs[1], label='coverage Q'); axs[1].grid(alpha=.25)
    fig.suptitle(f'Fitness landscape from {n:,} random suites, {pair_id(pair)} ({fit.regression_count} regressions in {inst.n:,} configs)',
                 fontweight='bold')
    fig.savefig(OUT / 'landscape_random_suites.png', dpi=180); plt.close(fig)
    small = a[a[:, 0] <= 20]
    return {'pair': pair_id(pair), 'suites': n, 'median_coverage_size_le_20': float(np.median(small[:, 1])),
            'median_recall_size_le_20': float(np.median(small[:, 2])), 'regressions': fit.regression_count, 'n': inst.n}


def persistence():
    pairs = available_pairs(ROOT / 'data/VP8'); rows = []
    for x, y in zip(pairs, pairs[1:]):
        tr, tg, _, _ = common_genome(filtered(load_instance(ROOT / 'data/VP8', *x, .05)),
                                     filtered(load_instance(ROOT / 'data/VP8', *y, .05)))
        fa, fb = Fitness(tr), Fitness(tg)
        rows.append({'target': pair_id(y), 'train_regressions': fa.regression_count, 'target_regressions': fb.regression_count,
                     'both': int((fa.regressions & fb.regressions).sum()),
                     'corr': float(np.corrcoef(fa.relative_change, fb.relative_change)[0, 1]),
                     'train_regressors_faster_next': (float(np.mean(fb.relative_change[fa.regressions] < 0))
                                                      if fa.regression_count else None)})
    lab = [r['target'].replace('v', '').replace('__', '→') for r in rows]; x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11, 4.6), layout='constrained')
    ax.bar(x - .2, [r['train_regressions'] for r in rows], .4, color='#8A9BB0', label='regressed in training transition (A→B)')
    ax.bar(x + .2, [r['target_regressions'] for r in rows], .4, color='#C2524E', label='regressed in target transition (B→C)')
    for i, r in enumerate(rows):
        ax.text(i, max(r['train_regressions'], r['target_regressions']) + 6, f"both: {r['both']}", ha='center', fontsize=8)
    ax.set_yscale('symlog', linthresh=10); ax.set_ylabel('Configurations (>5% slower)'); ax.set_xlabel('Target transition B→C (training transition is the one before it)')
    ax.set_xticks(x, lab, rotation=35, ha='right'); ax.grid(axis='y', alpha=.25); ax.legend(frameon=False, loc='upper left')
    ax.set_title('No configuration regressed in two consecutive transitions', fontweight='bold')
    fig.savefig(OUT / 'regression_persistence.png', dpi=180); plt.close(fig)
    return rows


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {'landscape': landscape(), 'persistence': persistence()}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary['landscape'], indent=1))
