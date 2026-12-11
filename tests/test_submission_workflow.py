import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from experiments.abstract_aligned_study import choose_point
from vp8sbse.data import Instance
from vp8sbse.llm import generate_study_pool
from vp8sbse.preferences import PROFILES, get_profile, translate
from experiments import llm8_comparison as study


def client_for(payload):
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(output_text=json.dumps(payload), model='mock-model', usage=None)
    return client


def instance():
    return Instance(('v1.0.0','v1.1.0'), ('a','b'), np.array([[0,0],[0,1],[1,0],[1,1],[0,0],[1,1],[0,1],[1,0]],dtype=np.uint8),
                    tuple(f'config-{i}' for i in range(8)), np.ones(8), np.ones(8)*1.1, .05)


def test_preference_defaults_overwrites_and_rejects_invalid(tmp_path):
    path = tmp_path/'preference.json'
    assert get_profile(path) == ('balanced', PROFILES['balanced'])
    translate('prioritize regression detection', output=path, client=client_for({'profile':'detection'}))
    assert get_profile(path) == ('detection', PROFILES['detection'])
    old = path.read_bytes()
    with pytest.raises(ValueError):
        translate('unsupported', output=path, client=client_for({'profile':'invented'}))
    assert path.read_bytes() == old
    translate('reduce cost', output=path, client=client_for({'profile':'cost'}))
    assert get_profile(path) == ('cost', PROFILES['cost'])


def test_detection_preference_changes_final_choice():
    front = [{'cost':5., 'coverage':.95, 'recall':.1, 'severity_recall':.1},
             {'cost':8., 'coverage':.75, 'recall':.9, 'severity_recall':.9}]
    balanced = {'max_cost':10., **{k:v for k,v in PROFILES['balanced'].items() if k != 'max_cost_fraction'}}
    detection = {'max_cost':10., **{k:v for k,v in PROFILES['detection'].items() if k != 'max_cost_fraction'}}
    assert choose_point(front, balanced) is front[0]
    assert choose_point(front, detection) is front[1]


def test_live_pool_rejects_duplicates_and_saves_valid_response(tmp_path):
    target = ('v1.1.0','v1.2.0')
    path = tmp_path/'pool.json'
    result = generate_study_pool(instance(), target, path, client=client_for({'suites':[[i] for i in range(8)]}))
    assert [s['suite_number'] for s in result['suites']] == [1,6,11,16,21,26,31,36]
    assert result['target_pair'] == 'v1.1.0__v1.2.0'
    assert json.loads(path.read_text())['prompt_context'].endswith('target outcomes excluded.')
    with pytest.raises(ValueError, match='duplicate'):
        generate_study_pool(instance(), target, tmp_path/'bad.json', client=client_for({'suites':[[0]]*8}))
    assert (tmp_path/'bad.invalid.json').exists()


def test_live_runner_uses_preference_and_eight_valid_suites(tmp_path, monkeypatch):
    pref = tmp_path/'preference.json'
    translate('prioritize regressions', output=pref, client=client_for({'profile':'detection'}))
    fake = client_for({'suites':[[i, i+10] for i in range(8)]})
    monkeypatch.setattr(study, 'generate_study_pool', lambda train, target, path, model:
                        generate_study_pool(train, target, path, model, client=fake))
    out = tmp_path/'live'
    monkeypatch.setattr('sys.argv', ['llm8_comparison', '--output', str(out), '--seed-source', 'live',
                        '--preference-file', str(pref), '--only-targets', 'v0.9.2__v0.9.5',
                        '--methods', 'nsga2', 'llm8_nsga2', 'interactive_llm8_nsga2',
                        '--seeds', '1', '--budget', '80'])
    study.main()
    runs = [json.loads(p.read_text()) for p in (out/'runs').glob('*.json')]
    assert len(runs) == 3
    assert all(r['evaluations'] == 80 and r['seed_source'] == 'live' for r in runs)
    assert all(r['preference_profile'] == PROFILES['detection'] for r in runs)
    assert (out/'llm_inputs'/'v0.9.2__v0.9.5.json').exists()
    assert fake.responses.create.call_count == 1
