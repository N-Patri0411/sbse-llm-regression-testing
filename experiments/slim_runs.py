"""Shrink raw run files after a study finishes, without losing anything the analysis uses.

Each run stores every archive snapshot with the full list of selected configuration
indices; that is ~95% of the bytes. This keeps all objective values, held-out scores,
the final-front suites (as indices) and the chosen suites in full, and drops only the
suite lists inside history snapshots and the redundant id strings on front points.
Everything removed is reproducible by re-running the deterministic search.
    python -m experiments.slim_runs results/abstract_aligned_study/main results/abstract_aligned_study/sensitivity
"""
import json, sys
from pathlib import Path

def slim(d):
    for h in d.get('history', []):
        for p in h.get('front', []):
            p.pop('suite', None); p.pop('suite_ids', None)
    for p in d.get('front', []):
        p.pop('suite_ids', None)
    if d.get('review'):
        for p in d['review'].get('front', []):
            p.pop('suite', None); p.pop('suite_ids', None)
    d['slimmed'] = 'history/review suite lists and front suite_ids removed by experiments/slim_runs.py'
    return d

if __name__ == '__main__':
    before = after = 0
    for root in sys.argv[1:]:
        for f in sorted(Path(root, 'runs').glob('*.json')):
            raw = f.read_text(encoding='utf8'); before += len(raw)
            d = json.loads(raw)
            if 'slimmed' in d: after += len(raw); continue
            out = json.dumps(slim(d), separators=(',', ':'), allow_nan=False)
            tmp = f.with_suffix('.json.tmp'); tmp.write_text(out, encoding='utf8'); tmp.replace(f); after += len(out)
    print(f'{before/1e9:.2f} GB -> {after/1e9:.2f} GB')
