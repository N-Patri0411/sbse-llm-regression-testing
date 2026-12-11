"""Translate engineer feedback into one validated, predefined search profile."""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / 'results/runtime/preference.json'
PROFILES = {
    'balanced': {'max_cost_fraction': .1, 'recall_weight': 0., 'severity_weight': 0., 'coverage_weight': .5, 'cost_weight': .5},
    'detection': {'max_cost_fraction': .1, 'recall_weight': .5, 'severity_weight': .5, 'coverage_weight': 0., 'cost_weight': 0.},
    'coverage': {'max_cost_fraction': .1, 'recall_weight': 0., 'severity_weight': 0., 'coverage_weight': 1., 'cost_weight': 0.},
    'cost': {'max_cost_fraction': .1, 'recall_weight': 0., 'severity_weight': 0., 'coverage_weight': 0., 'cost_weight': 1.},
}


def get_profile(path=CURRENT):
    path = Path(path)
    if not path.exists():
        return 'balanced', dict(PROFILES['balanced'])
    record = json.loads(path.read_text(encoding='utf-8'))
    name = record['profile']
    if name not in PROFILES or record['weights'] != PROFILES[name]:
        raise ValueError(f'Invalid preference profile in {path}')
    return name, dict(PROFILES[name])


def translate(feedback, model=None, output=CURRENT, client=None):
    if not feedback.strip():
        raise ValueError('Engineer feedback must not be empty')
    load_dotenv(ROOT / '.env')
    model = model or os.environ.get('OPENAI_MODEL') or 'gpt-6-luna'
    if client is None:
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('OPENAI_API_KEY is missing; set it in .env or the environment')
        from openai import OpenAI
        client = OpenAI()
    prompt = ('Select exactly one predefined testing preference: balanced (coverage and cost), '
              'detection (recall and severity), coverage (feature pairs), or cost (lower runtime). '
              'Do not invent weights or modify the cost limit. Engineer feedback: ' + feedback)
    response = client.responses.create(model=model, input=prompt, text={'format': {
        'type':'json_schema', 'name':'testing_preference', 'strict':True,
        'schema':{'type':'object','properties':{'profile':{'type':'string','enum':list(PROFILES)}},
                  'required':['profile'],'additionalProperties':False}}})
    parsed = json.loads(response.output_text)
    name = parsed.get('profile')
    if set(parsed) != {'profile'} or name not in PROFILES:
        raise ValueError('LLM returned an invalid preference; existing preference was not changed')
    record = {'profile':name, 'weights':PROFILES[name], 'feedback':feedback,
              'model':model, 'response_model':response.model, 'prompt':prompt,
              'response':response.output_text}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.json.tmp')
    temp.write_text(json.dumps(record, indent=2), encoding='utf-8')
    os.replace(temp, output)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback', required=True, help='Engineer priorities in natural language')
    parser.add_argument('--model', help='Override OPENAI_MODEL')
    parser.add_argument('--output', type=Path, default=CURRENT)
    args = parser.parse_args()
    result = translate(args.feedback, args.model, args.output)
    print(f"Saved {result['profile']} preference to {args.output}: {result['weights']}")


if __name__ == '__main__':
    main()
