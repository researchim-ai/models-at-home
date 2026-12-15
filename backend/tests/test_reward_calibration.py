import pytest
from backend.services.rewards.calibration import Calibration, fit


def data():
    return dict(recipe=dict(terms=[dict(id='exact_match', weight=-.5)]),
                pairs=[dict(chosen='red',rejected='blue',reference='red'),
                       dict(chosen='one',rejected='two',reference='one',validation=True)])


@pytest.mark.parametrize('kind',['llm','vlm'])
def test_fit_holdout_isolation(kind):
    req = data()
    result = fit(kind,Calibration(**req))
    assert result['validation']['before']==0 and result['validation']['after']==1
    req['pairs'][1]['reference']='two'
    other = fit(kind,Calibration(**req))
    assert other['recipe']==result['recipe'] and other['validation']['after']==0


def test_reject_reversed_and_external_pairs():
    req = data()
    req['pairs'][1].update(chosen='blue',rejected='red',reference='red')
    with pytest.raises(ValueError,match='duplicate'):
        fit('llm',Calibration(**req))
    req['recipe']['terms']=[dict(id='judge',weight=1,param='model')]
    with pytest.raises(ValueError,match='local'):
        fit('llm',Calibration(**req))


@pytest.mark.parametrize('kind',['llm','vlm'])
def test_neural_recipe_roundtrip_and_holdout(kind):
    from backend.services.rewards.recipe import Recipe, evaluate_recipe
    req = data()
    req['mode']='neural'
    result = fit(kind, Calibration(**req))
    req['pairs'][1]['chosen']='alternative'
    assert fit(kind,Calibration(**req))['recipe']==result['recipe']
    recipe = Recipe.model_validate(result['recipe'])
    assert recipe.neural is not None
    assert evaluate_recipe(kind,recipe,'red','red')['total'] > evaluate_recipe(kind,recipe,'blue','red')['total']
    assert result['train']['after']==1


@pytest.mark.parametrize('kind,stage',[('llm','grpo'),('vlm','vlm_grpo')])
def test_neural_export_and_scoring(client,workspace,kind,stage):
    request = dict(**data(),mode='neural')
    recipe = client.post(f'/api/training/rewards/{kind}/calibrate',json=request).json()['recipe']
    sample = dict(answer='blue',reference='red')
    preview = client.post(f'/api/training/rewards/{kind}/lab',json=dict(recipe=recipe,samples=[sample])).json()
    path = workspace/'tiny.jsonl'
    path.write_text('{}')
    payload = dict(stage=stage,model_path='base',dataset_path=str(path),grpo_reward_recipe=recipe)
    notebook = client.post('/api/training/notebook/'+kind,json=payload)
    assert notebook.status_code==200, notebook.text[:300]
    assert 'backend/services/rewards/neural.py' in notebook.json()['metadata']['studio']['sha256']
    if kind=='llm':
        from backend.services.rewards.text import build_reward
        score=build_reward(payload).batch_call
    else:
        from backend.services.rewards.vision import reward_function
        score=reward_function('exact_match',recipe=recipe)
    assert float(score(['blue'],['red'])[0]) == pytest.approx(preview['rows'][0]['total'])
