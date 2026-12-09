"""Build per-transition LLM pool files from the cached GPT responses in seeds/.

The abstract-aligned study searches on transition A->B and scores the chosen
suite on the next transition B->C. Its LLM seed must come from a response that
saw only A->B context. seeds/<A>__<B>.json holds exactly that: one cached
gpt-5.6-luna response per adjacent pair, made from 128 sampled eligible
configurations and their feature values only (no runtimes or labels).
This script repackages those responses as pools keyed by the target pair, so
the study needs no new API calls. Suites are numbered from 1 in response order.
The 128 candidate ids are stored too, so the size-matched random control can draw
from exactly the same candidate pool the model saw.
"""
import argparse, json
from pathlib import Path
from vp8sbse.data import available_pairs

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', default='seeds')
    ap.add_argument('--data', default='data/VP8')
    ap.add_argument('--output', default='results/abstract_aligned_study/llm_pools')
    a = ap.parse_args()
    out = ROOT / a.output; out.mkdir(parents=True, exist_ok=True)
    pairs = available_pairs(ROOT / a.data)
    for train, target in zip(pairs, pairs[1:]):
        tid, gid = '__'.join(train), '__'.join(target)
        src = ROOT / a.seeds / f'{tid}.json'
        rec = json.loads(src.read_text(encoding='utf8'))
        assert rec['pair'] == list(train), src
        # Candidate configurations shown to the model. A configuration id is its encoded feature string.
        cands = json.loads(rec['prompt'].split('Candidates:\n', 1)[1])
        cand_ids = [''.join(str(int(v)) for v in c['features'].values()) for c in cands]
        assert all(i in set(cand_ids) for s in rec['accepted_suites'] for i in s), f'suite outside candidates: {src}'
        pool = {'training_pair': tid, 'target_pair': gid, 'model': rec['model'],
                'response_model': rec.get('response_model'), 'source_file': str(src.relative_to(ROOT)),
                'candidate_count': len(cand_ids), 'candidate_ids': cand_ids, 'api_seconds': rec.get('api_seconds', 0.0),
                'prompt_context': 'release pair name plus encoded features of 128 sampled training-pair configurations; no runtimes, no regression labels, no target data',
                'suites': [{'suite_number': i + 1, 'config_ids': ids, 'profile': 'diverse option combinations'}
                           for i, ids in enumerate(rec['accepted_suites'])]}
        (out / f'{gid}.json').write_text(json.dumps(pool, indent=2), encoding='utf8')
        print(f'{tid} -> {gid}: {len(pool["suites"])} suites')

if __name__ == '__main__':
    main()
