"""Generate auditable LLM seed suites without exposing measurements."""
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

DEFAULT_MODEL = 'gpt-6-luna'


def generate_study_pool(training, target_pair, output_path, model=None, client=None):
    """Generate eight suites from historical measurements, never target outcomes."""
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
    model = model or os.environ.get('OPENAI_MODEL') or DEFAULT_MODEL
    if client is None:
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('OPENAI_API_KEY is missing; set it in .env or the environment')
        from openai import OpenAI
        client = OpenAI()
    changes = training.new_runtime / training.old_runtime - 1.0
    candidates = [{'index': i, 'id': training.configuration_ids[i],
                   'features': training.features[i].tolist(),
                   'historical_change': round(float(changes[i]), 6),
                   'historical_runtime': float(training.new_runtime[i])}
                  for i in range(training.n)]
    prompt = ('Choose exactly eight diverse nonempty VP8 regression test suites from the eligible '
              'candidate indices below. Use only prior-transition evidence; the target outcomes are unknown. '
              'Balance historical regressions, feature diversity, and execution cost. '
              'Return JSON with a suites array, each item an array of distinct integer indices. '
              f'Training transition: {training.pair}; target transition: {target_pair}. '
              f'Feature names: {json.dumps(training.feature_names)}. Candidates: {json.dumps(candidates, separators=(",", ":"))}')
    schema = {'type':'object','properties':{'suites':{'type':'array','items':
              {'type':'array','items':{'type':'integer'}}}},'required':['suites'],'additionalProperties':False}
    response = client.responses.create(model=model, input=prompt,
        text={'format':{'type':'json_schema','name':'vp8_suites','strict':True,'schema':schema}})
    raw = response.output_text
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        parsed = json.loads(raw)
        suites = parsed.get('suites')
        if set(parsed) != {'suites'} or not isinstance(suites, list) or len(suites) != 8:
            raise ValueError('Live response must contain exactly eight suites')
        seen = set()
        ids = (1, 6, 11, 16, 21, 26, 31, 36)
        records = []
        for number, indices in zip(ids, suites):
            if (not isinstance(indices, list) or not indices or
                any(type(i) is not int or i < 0 or i >= training.n for i in indices) or
                len(indices) != len(set(indices))):
                raise ValueError(f'Invalid suite #{number}: indices must be distinct eligible integers')
            key = tuple(sorted(indices))
            if key in seen:
                raise ValueError('Live response contains duplicate suites')
            seen.add(key)
            records.append({'suite_number':number, 'indices':list(key),
                            'config_ids':[training.configuration_ids[i] for i in key],
                            'profile':'live LLM suggestion'})
    except (ValueError, TypeError, AttributeError) as exc:
        diagnostic = path.with_suffix('.invalid.json')
        diagnostic.write_text(json.dumps({'model':model, 'prompt':prompt, 'response':raw, 'error':str(exc)}), encoding='utf-8')
        raise ValueError(f'Invalid LLM response saved to {diagnostic}: {exc}') from exc
    record = {'target_pair':'__'.join(target_pair), 'training_pair':'__'.join(training.pair),
              'candidate_count':training.n, 'model':model, 'response_model':response.model,
              'prompt':prompt, 'response':raw, 'suites':records,
              'prompt_context':'Prior transition features, relative runtime changes and runtimes; target outcomes excluded.',
              'source':'live', 'usage':response.usage.model_dump() if getattr(response, 'usage', None) else None}
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, separators=(',', ':')), encoding='utf-8')
    os.replace(temporary, path)
    return record


def generate_seeds(instance, output_path, model, random_seed=42, candidate_count=128):
    from openai import OpenAI
    load_dotenv()
    if not os.environ.get('OPENAI_API_KEY'):
        raise RuntimeError('OPENAI_API_KEY is missing. Add it to .env or your environment.')
    rng = np.random.default_rng(random_seed)
    indices = sorted(rng.choice(instance.n, min(candidate_count, instance.n), replace=False).tolist())
    candidates = [{'index': i, 'features': {name: int(value) for name, value in zip(instance.feature_names, instance.features[i])}}
                  for i in indices]
    prompt = ('Select eight diverse test suites for VP8 configuration regression testing. '
              'Use only candidate indices supplied below. Return JSON as {"suites": [[index, ...], ...]}. '
              'Each suite must contain 4 to 20 distinct indices. Cover varied option combinations. '
              'Do not infer future performance measurements. Release pair: '
              + ' to '.join(instance.pair) + '\nCandidates:\n' + json.dumps(candidates))
    response = OpenAI().responses.create(model=model, input=prompt,
        text={'format': {'type': 'json_schema', 'name': 'seed_suites', 'strict': True,
                         'schema': {'type': 'object', 'properties': {'suites': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'integer'}}}}, 'required': ['suites'], 'additionalProperties': False}}})
    raw = response.output_text
    parsed = json.loads(raw)
    allowed = set(indices)
    accepted, rejected, seen = [], [], set()
    for suite in parsed.get('suites', []):
        if not isinstance(suite, list) or not 4 <= len(suite) <= 20 or any(type(i) is not int or i not in allowed for i in suite) or len(set(suite)) != len(suite):
            rejected.append(suite)
            continue
        key = tuple(sorted(suite))
        if key in seen:
            rejected.append(suite)
            continue
        seen.add(key)
        accepted.append([instance.configuration_ids[i] for i in key])
    record = {'model': model, 'response_model': response.model, 'pair': list(instance.pair), 'random_seed': random_seed,
              'prompt': prompt, 'response': raw, 'accepted_suites': accepted, 'rejected_suites': rejected}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(record, indent=2), encoding='utf-8')
    if not accepted:
        raise ValueError(f'No valid suites returned; response saved to {output_path}')
    return record


def load_seeds(instance, path):
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    if record['pair'] != list(instance.pair):
        raise ValueError('Seed file release pair does not match the instance')
    lookup = {config: i for i, config in enumerate(instance.configuration_ids)}
    suites = []
    for ids in record['accepted_suites']:
        if not ids or any(config not in lookup for config in ids):
            raise ValueError('Seed file contains an ineligible or empty suite')
        bits = np.zeros(instance.n, dtype=np.uint8)
        for config in ids:
            bits[lookup[config]] = 1
        suites.append(bits)
    if not suites:
        raise ValueError('Seed file has no valid suites')
    return suites
