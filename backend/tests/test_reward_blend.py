import pytest

from backend.services.rewards.registry import fingerprint
from backend.services.rewards.vision import reward_function
from backend.services.rewards.text import build_reward


@pytest.mark.parametrize('kind,stage', [('llm', 'grpo'), ('vlm', 'vlm_grpo')])
def test_blend_preview_matches_worker_and_notebook(client, workspace, kind, stage):
    secondary = dict(id='token_f1', percent=40)
    example = dict(primary='exact_match', secondary=secondary, answer='red blue blue', reference='red')
    result = client.post(f'/api/training/rewards/{kind}/preview', json=example)
    assert result.json() == dict(primary=0, secondary=.5, total=.2)
    data = workspace / 'sample.jsonl'
    data.write_text('{}')
    config = dict(stage=stage, model_path='base', dataset_path=str(data), grpo_reward_fn='exact_match',
                  grpo_secondary_reward=secondary)
    response = client.post('/api/training/notebook/' + kind, json=config)
    assert response.status_code == 200, response.text[:200]
    files = response.json()['metadata']['studio']['sha256']
    assert {'backend/services/rewards/blend.py', 'backend/services/rewards/token_f1.py'} <= files.keys()
    if kind == 'llm':
        for conflict in [dict(grpo_reward_rules=[{'type': 'math'}]), dict(parallel_mode='multi_gpu')]:
            assert client.post('/api/training/notebook/llm', json={**config, **conflict}).status_code == 400
        pytest.importorskip('homellm.training.rl.rewards.base')
        score = build_reward(config).batch_call
    else:
        score = reward_function('exact_match', secondary=secondary)
    assert float(score([example['answer']], [example['reference']])[0]) == pytest.approx(.2)
    assert not list((workspace / '.runs').glob('*/config.json'))


@pytest.mark.parametrize('key,weight', [('exact_match', 20), ('contains', 20), ('token_f1', 0),
                                         ('token_f1', 100), ('token_f1', True), ('math', 50)])
def test_invalid_mixes_rejected(client, key, weight):
    response = client.post('/api/training/rewards/llm/preview',
                           json=dict(primary='exact_match', secondary=dict(id=key, percent=weight),
                                     answer='blue', reference='blue'))
    assert response.status_code in (400, 422)


def test_single_reward_checkpoints_keep_original_signature():
    payload = {'grpo_secondary_reward': None}
    fingerprint({}, payload)
    assert payload == {}
    fingerprint(dict(grpo_secondary_reward=dict(id='token_f1', percent=10)), payload)
    assert payload['secondary_reward_version'] == 1
    assert payload['grpo_secondary_reward']['percent'] == 10
