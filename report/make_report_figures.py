"""Report figures drawn from the saved study summaries (no raw runs needed).
Run: python report/make_report_figures.py  -> report/figures/*.png"""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / 'results/abstract_aligned_study'
OUT = ROOT / 'report/figures'; OUT.mkdir(exist_ok=True)
F = json.loads((S / 'final_numbers.json').read_text())
M = ['random_search', 'coverage_greedy', 'nsga2', 'matched_random_seed_nsga2', 'llm_seed_nsga2', 'interactive_llm_nsga2']
LAB = {'random_search': 'Random search', 'coverage_greedy': 'Coverage-greedy', 'nsga2': 'NSGA-II',
       'matched_random_seed_nsga2': 'NSGA-II + size-matched random seed', 'llm_seed_nsga2': 'NSGA-II + LLM seed',
       'interactive_llm_nsga2': 'NSGA-II + LLM seed + midpoint preference'}
COL = {'random_search': '#66798A', 'coverage_greedy': '#D19B2C', 'nsga2': '#245E9B', 'matched_random_seed_nsga2': '#A66B21',
       'llm_seed_nsga2': '#00877D', 'interactive_llm_nsga2': '#C2524E'}

fig, ax = plt.subplots(figsize=(9, 4.6), layout='constrained')
for m in M:
    e, v = zip(*F['convergence'][m]); ax.plot(e, v, marker='o', ms=3.5, color=COL[m], label=LAB[m])
ax.set(xlabel='Objective evaluations (40 per generation, initial population included)', ylabel='Median training hypervolume',
       title='Convergence on the 9 transitions with training regressions (30 runs each)')
ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8.5, ncol=2, loc='center right')
fig.savefig(OUT / 'convergence.png', dpi=170); plt.close(fig)

s = F['summary']; x = np.arange(len(M))
fig, ax = plt.subplots(figsize=(9, 3.9), layout='constrained')
ax.bar(x - .2, [s[m]['det_target_recall'] for m in M], .4, color=[COL[m] for m in M], label='observed next-release recall')
ax.bar(x + .2, [s[m]['chance_recall_det'] for m in M], .4, color='none', edgecolor='#333', hatch='//', label='chance (random suite of the same size)')
ax.set_xticks(x, [LAB[m].replace('NSGA-II + ', 'NSGA-II +\n') for m in M], fontsize=8)
ax.set(ylabel='Median recall on the next release', title='Next-release recall of the detection-chosen suite (9 transitions with held-out regressions)')
ax.grid(axis='y', alpha=.25); ax.legend(frameon=False, fontsize=9)
fig.savefig(OUT / 'heldout_vs_chance.png', dpi=170); plt.close(fig)
print('wrote', *sorted(p.name for p in OUT.glob('*.png')))
