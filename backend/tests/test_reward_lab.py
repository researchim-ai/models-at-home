import json

import pytest

from backend.services.rewards import external
from backend.services.rewards.recipe import Recipe, evaluate_recipe
from backend.services.rewards.registry import fingerprint

TERMS = [dict(id='exact_match', weight=.6), dict(id='token_f1', weight=.4),
         dict(id='length', weight=-.2, param='2'), dict(id='repetition', weight=-.1)]
RECIPE = dict(terms=TERMS)


@pytest.mark.parametrize('kind,stage', [('llm','grpo'),('vlm','vlm_grpo')])
def test_score_parity_and_export(client, workspace, kind, stage):
    answer = 'red blue red blue'
    preview = client.post(f'/api/training/rewards/{kind}/lab', json=dict(recipe=RECIPE,
                          samples=[dict(answer=answer, reference='red'), dict(answer='red', reference='red')]))
    assert preview.status_code == 200
    row = preview.json()['rows'][0]
    assert row['total'] == pytest.approx(.4*.4 - .2*.5 - .1/3)
    assert preview.json()['rows'][1]['total'] == 1
    assert row['total'] == pytest.approx(sum(p['contribution'] for p in row['parts']))
    data = workspace / 'sample.jsonl'
    data.write_text('{}')
    payload = dict(stage=stage, model_path='base', dataset_path=str(data), grpo_reward_recipe=RECIPE)
    url = '/api/training/notebook/' + kind
    exported = client.post(url, json=payload)
    assert exported.status_code == 200, exported.text[:180]
    assert 'backend/services/rewards/recipe.py' in exported.json()['metadata']['studio']['sha256']
    assert client.post(url, json={**payload, 'grpo_secondary_reward':dict(id='token_f1',percent=50)}).status_code == 400
    if kind == 'llm':
        from backend.services.rewards.text import build_reward
        scorer = build_reward(payload).batch_call
    else:
        from backend.services.rewards.vision import reward_function
        scorer = reward_function('exact_match', recipe=RECIPE)
    assert float(scorer([answer], ['red'])[0]) == pytest.approx(row['total'])
    signature = {}
    fingerprint(payload, signature)
    assert signature['recipe_extensions']['token_f1'] == 1
    assert signature['grpo_reward_recipe'] == RECIPE


@pytest.mark.parametrize('key,answer,ref,param,expected', [
    ('numeric','0.5','1/2','',1), ('numeric','1/0','1','',0),
    ('xml','<x/>','','',1), ('xml','<!DOCTYPE x><x/>','','',0),
    ('json','[NaN]','','',0), ('json','{}','','',1),
    ('tool','{"arguments":{},"name":"go"}','{"name":"go","arguments":{}}','',1),
    ('structure','<think>ok</think><answer>A</answer>','','',1),
    ('regex','ABC-12','',r'^ABC-\d+$',1), ('contains','red blue','RED','',1),
])
def test_components(key,answer,ref,param,expected):
    recipe = Recipe(terms=[dict(id=key,param=param,weight=1)])
    assert evaluate_recipe('llm',recipe,answer,ref)['total'] == expected


def test_reject_invalid_recipes_and_flag_empty_best(client):
    url = '/api/training/rewards/llm/lab'
    samples = [dict(answer='', reference='a'), dict(answer='b', reference='a')]
    for terms in [[], TERMS*2, [dict(id='bad',weight=1)], [dict(id='xml',weight=0)],
                  [dict(id='regex',weight=1,param='(')], [dict(id='length',weight=1,param='-1')]]:
        assert client.post(url,json=dict(recipe=dict(terms=terms),samples=samples)).status_code == 422
    result = client.post(url,json=dict(recipe=RECIPE,samples=samples)).json()
    assert {'constant','empty_best'} <= set(result['warnings'])


def test_model_adapters(monkeypatch):
    def local(endpoint, body):
        assert body['model'] == 'demo'
        if endpoint == 'embeddings':
            return dict(data=[dict(index=1,embedding=[3.,4.]),dict(index=0,embedding=[1.,0.])])
        return dict(choices=[dict(message=dict(content='0.8'))])
    monkeypatch.setattr(external,'_local',local)
    assert external.score('semantic','demo','a','b') == pytest.approx(.6)
    assert external.score('judge','demo','a','b') == .8


@pytest.mark.parametrize('pattern', ['a{,999999}', '(a{200}){200}', '(?R)'])
def test_unbounded_pattern_rejected(pattern):
    with pytest.raises(ValueError):
        Recipe(terms=[dict(id='regex', weight=1, param=pattern)])


def test_invalid_tool_target_even_when_answer_is_malformed():
    with pytest.raises(ValueError, match='Tool reference'):
        evaluate_recipe('vlm', Recipe(terms=[dict(id='tool', weight=1)]), 'bad', 'bad')


def test_reward_generator(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    from backend.services.rewards.__main__ import PACKAGE, ROOT, scaffold

    shutil.copytree(ROOT / PACKAGE, tmp_path / PACKAGE, ignore=shutil.ignore_patterns('__pycache__'))
    (tmp_path / 'backend/tests').mkdir()
    for folder in ('backend', 'backend/services'):
        (tmp_path / folder / '__init__.py').touch()
    for name in ('length', 'math', 'token_f1', '../x', 'class'):
        with pytest.raises(ValueError):
            scaffold(tmp_path, name, 'Test')
    scaffold(tmp_path, 'custom_points', 'Test')
    subprocess.run([sys.executable, '-m', 'pytest', '-q', 'backend/tests/test_reward_custom_points.py'],
                   cwd=tmp_path, env={**os.environ, 'PYTHONPATH': str(tmp_path)}, check=True)
