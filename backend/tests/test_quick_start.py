import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from backend.routes import training
from backend.services import quick_start as qs

URL = '/api/training/quick/'


@pytest.fixture
def machine(workspace, monkeypatch):
    folder = workspace / 'model'
    folder.mkdir()
    (folder / 'config.json').write_text(
        json.dumps({'model_type': 'llama', 'hidden_size': 8, 'num_hidden_layers': 1, 'vocab_size': 128})
    )
    (folder / 'tokenizer.json').write_text('{}')
    save_file(
        {
            f'model.layers.0.self_attn.{k}_proj.weight': np.ones((8, 8), dtype='float32')
            for k in ('q', 'v')
        },
        str(folder / 'model.safetensors'),
    )
    hw = {
        'gpus': [
            {'name': 'test', 'id': i, 'uuid': str(i), 'free_gib': free, 'total_gib': 24}
            for i, free in enumerate((6, 20))
        ],
        'disk_free_gib': 200,
    }
    monkeypatch.setattr(qs, 'hardware', lambda _: hw)
    monkeypatch.setattr(qs, 'precision', lambda _: 'bf16')
    return hw


def request(client, recipe='chat'):
    path = client.post(URL + 'example', json={'recipe': recipe}).json()['path']
    return {'model_path': 'model', 'recipe': recipe, 'dataset_path': path, 'steps': 20}


@pytest.mark.parametrize('recipe', ['chat', 'instruct', 'grpo'])
def test_launch_checked_plan(client, machine, monkeypatch, recipe, workspace):
    body = request(client, recipe)
    plan = client.post(URL + 'plan', json=body).json()
    assert plan['issue'] is None and plan['data']['count'] == 32
    assert plan['gpu']['id'] == 1 and plan['seconds'] is None
    cfg = plan['config']
    assert cfg['stage'] == ('grpo' if recipe == 'grpo' else 'sft')
    assert cfg['tuning_method'] == 'lora'
    assert cfg['lora_target_modules'] == ['q_proj', 'v_proj']
    launched = []

    def launch(req):
        launched.append(req)
        return {'run_id': 'test'}

    monkeypatch.setattr(training, 'start_training', launch)
    assert client.post(URL + 'start', json=dict(body, id=plan['id'])).json() == {'run_id': 'test'}
    assert launched[0].max_steps == 20 and launched[0].gpu_ids == [1]
    run = workspace / '.runs' / '20261230_000000'
    run.mkdir()
    (run / 'config.json').write_text(json.dumps(cfg))
    (run / 'metrics.json').write_text(
        json.dumps({'current_step': 10, 'elapsed_seconds': 4, 'status': 'completed'})
    )
    assert client.post(URL + 'plan', json=body).json()['seconds'] == 8
    other = client.post(URL + 'plan', json=dict(body, gpu=0)).json()
    assert other['seconds'] is None and other['gpu']['id'] == 0
    with open(body['dataset_path'], 'a') as f:
        f.write('\n')
    assert client.post(URL + 'start', json=dict(body, id=plan['id'])).status_code == 409
    assert len(launched) == 1


@pytest.mark.parametrize(
    'row,issue',
    [
        ('', 'empty'),
        ('x', 'json'),
        ('{}', 'chat'),
        ('{"image":"a"}', 'text_only'),
        ('x' * 1048577, 'large_row'),
    ],
)
def test_bad_row(client, machine, row, issue):
    body = request(client)
    with open(body['dataset_path'], 'w') as f:
        f.write('\n' + row)
    result = client.post(URL + 'plan', json=body).json()
    assert result == {'issue': issue, 'line': None if issue == 'empty' else 2}


def test_resource_changes(client, machine, monkeypatch):
    body = request(client)
    monkeypatch.setattr(
        qs, 'estimate', lambda model, ctx, rl, quantized: [5, 10] if quantized else [18, 22]
    )
    plan = client.post(URL + 'plan', json=body).json()
    assert plan['config']['tuning_method'] == 'qlora' and not plan['issue']
    for issue in ('disk', 'memory', 'gpu'):
        if issue == 'disk':
            machine['disk_free_gib'] = 0
        if issue == 'memory':
            machine['gpus'].pop()
        if issue == 'gpu':
            machine['gpus'].clear()
        result = client.post(URL + 'start', json=dict(body, id=plan['id']))
        assert result.status_code == 409 and result.json()['detail'] == issue


def test_incomplete_download(client, machine, workspace):
    body = request(client)
    (workspace / 'model' / 'model.safetensors.index.json').write_text(
        '{"weight_map":{"a":"missing.safetensors"}}'
    )
    assert client.post(URL + 'plan', json=body).json()['issue'] == 'weights'
    assert client.post(URL + 'plan', json=dict(body, steps=0)).status_code == 422
    assert client.post(URL + 'plan', json=dict(body, config={})).status_code == 422


@pytest.mark.parametrize('tokens,expected', [(123, 128), (129, 129)])
def test_padded_vocabulary_only_grows(tokens, expected):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from homellm.models.adapters import ModelAdapter

    resize = Mock()
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=128), resize_token_embeddings=resize)
    ModelAdapter().prepare_for_training(model, range(tokens), {})
    assert model.config.vocab_size == expected
    if tokens > 128:
        resize.assert_called_once_with(tokens)
    else:
        resize.assert_not_called()


FLOW = '/api/training/workflows/'


def test_workflow_isolated_splits_and_changed_data(client, machine, workspace):
    from backend.services.pipelines.workflow_data import prepare
    from backend.services.pipelines.workflow_plan import Workflow, review

    data = workspace / 'datasets' / 'source.jsonl'
    rows = [
        {'instruction': 'First', 'output': 'yes'},
        {'prompt': 'First  ', 'answer': 'yes'},
        {'messages': [{'role': 'user', 'content': 'Second'}, {'role': 'assistant', 'content': 'no'}]},
        {'prompt': 'Third', 'reference': '3'},
    ]
    data.write_text('\n'.join(map(json.dumps, rows)))
    req = {'model_path': 'model', 'dataset_path': str(data), 'holdout': 1, 'seed': 15}
    summary, plan, _ = review(Workflow(**req))
    assert summary['data']['removed'] == 1
    assert summary['stages'] == ['data', 'sft', 'grpo', 'evaluate']
    folder = workspace / 'prepared'
    assert prepare(plan, folder) == summary['data']

    def read(name):
        return [json.loads(row) for row in (folder / (name + '.jsonl')).read_text().splitlines()]

    train = [row['messages'][0]['content'] for row in read('sft')]
    assert train == [row['prompt'] for row in read('grpo')]
    assert len(train) == 2 and read('test')[0]['prompt'] not in train
    data.write_text(data.read_text() + '\n')
    assert client.post(FLOW + 'start', json={**req, 'id': summary['id']}).status_code == 409
    with pytest.raises(ValueError, match='Dataset changed'):
        prepare(plan, folder)
    data.write_text(data.read_text() + json.dumps({'prompt': 'First', 'answer': 'no'}))
    assert 'Conflicting' in client.post(FLOW + 'plan', json=req).text


def test_workflow_objectives_and_boundaries(client, machine):
    from backend.services.posttraining import REGISTRY

    req = {'model_path': 'model', 'holdout': 0}
    for key, objective in REGISTRY.items():
        result = client.post(FLOW + 'plan', json={**req, 'algorithm': key, 'sft_steps': 0})
        if objective.mode == 'rollout':
            assert result.is_success, (key, result.text)
            assert result.json()['stages'] == ['data', 'grpo']
        else:
            assert result.status_code == 400
    assert client.post(FLOW + 'plan', json={**req, 'policy_steps': 0}).json()['stages'] == [
        'data',
        'sft',
    ]
    assert client.post(FLOW + 'plan', json={**req, 'policy_steps': 0, 'sft_steps': 0}).status_code == 400
    assert client.post(FLOW + 'plan', json={**req, 'holdout': 64}).status_code == 400
    assert client.post(FLOW + 'plan', json={**req, 'generator': 'unknown'}).status_code == 422
    assert client.post('/api/training/notebook/workflow', json={}).status_code == 400


def test_workflow_repeat_verifies_adapter_and_reuses_sft(client, machine, workspace, monkeypatch):
    from backend.services import processes
    from backend.services.pipelines import workflow_run

    monkeypatch.setattr(processes, 'launch', lambda *args, **kwargs: None)
    req = {'model_path': 'model', 'holdout': 0}
    plan = client.post(FLOW + 'plan', json=req).json()
    key = client.post(FLOW + 'start', json={**req, 'id': plan['id']}).json()['id']
    folder = workspace / '.pipelines' / key
    calls = []

    def train(plan, folder, stage, previous, publish):
        calls.append((stage, previous))
        adapter = folder / stage
        adapter.mkdir()
        (adapter / 'adapter_config.json').write_text('{}')
        (adapter / 'adapter_model.safetensors').write_bytes(b'weights')
        return {'adapter': str(adapter), 'sha256': workflow_run.checksum(adapter)}

    monkeypatch.setattr(workflow_run, 'train', train)
    workflow_run.execute(workflow_run.read(folder / 'job.json')['plan'], folder)
    assert calls == [('sft', None), ('grpo', str(folder / 'sft'))]
    url = FLOW + 'runs/' + key
    assert client.get(url).json()['status'] == 'completed'
    retry = client.post(url + '/repeat/grpo').json()['id']
    new = workspace / '.pipelines' / retry
    job = workflow_run.read(new / 'job.json')
    workflow_run.execute(job['plan'], new, completed=job['reuse'])
    assert len(calls) == 3 and calls[-1] == calls[1]
    (folder / 'sft' / 'adapter_model.safetensors').write_bytes(b'changed')
    assert client.post(url + '/repeat/grpo').status_code == 409
    assert client.post(url + '/repeat/evaluate').status_code == 409
    assert len(client.get(FLOW + 'runs').json()) == 2


def test_workflow_notebook_includes_source_and_runs_offline_check(
    client, machine, workspace, monkeypatch
):
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell

    source = request(client, 'grpo')['dataset_path']
    req = {'model_path': str(workspace / 'model'), 'dataset_path': source, 'algorithm': 'dapo'}
    plan = client.post(FLOW + 'plan', json=req).json()
    body = {'request': req, 'id': plan['id']}
    result = client.post('/api/training/notebook/workflow?include_data=true', json=body)
    assert result.is_success, result.text[:500]
    book = result.json()
    nbformat.validate(book)
    info = book['metadata']['studio']
    assert info['objective'] == 'dapo' and info['embedded_bytes'] > 0
    assert 'backend/services/pipelines/workflow_run.py' in info['sha256']
    assert 'backend/services/llm_native_trainer.py' in info['sha256']
    assert 'models-at-home/homellm/app/trainer_worker.py' in info['sha256']
    assert client.post('/api/notebooks/validate', json={'notebook': book}).is_success
    from pathlib import Path

    Path(source).rename(workspace / 'hidden.jsonl')
    monkeypatch.chdir(workspace)
    shell = InteractiveShell.instance()
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            shell.run_cell(cell['source']).raise_error()
    folder = shell.user_ns['checked'] / 'workflow'
    assert not shell.user_ns['START_TRAINING']
    assert shell.user_ns['WORKFLOW_GPU'] is None
    assert callable(shell.user_ns['inspect_update'])
    replay = shell.user_ns['pipeline']
    relocated = replay('check', gpu_override=0)
    settings = json.loads((relocated / 'settings.json').read_text())
    assert all(s['gpu_ids'] == [0] for s in settings['stages'].values())
    assert all(s['gpu_ids'] == [1] for s in shell.user_ns['config']['stages'].values())
    with pytest.raises(ValueError, match='WORKFLOW_GPU'):
        replay('check', gpu_override=-1)
    assert len((folder / 'data/test.jsonl').read_text().splitlines()) == 8


def test_workflow_stop_clears_own_training_status_during_startup(client, workspace, monkeypatch):
    from backend.paths import atomic_json
    from backend.services import processes

    folder = workspace / '.pipelines' / 'pipeline1'
    atomic_json(folder / 'job.json', {})
    atomic_json(folder / 'metrics.json', {'status': 'running', 'stage': 'sft', 'current': {}})
    for key in ('unrelated', 'ours'):
        path = workspace / '.runs' / key
        data = folder / 'data/sft.jsonl' if key == 'ours' else workspace / 'datasets/other.jsonl'
        atomic_json(
            path / 'config.json',
            {'dataset_path': str(data), 'experiment_name': 'Pipeline pipeline · sft'},
        )
        atomic_json(path / 'metrics.json', {'status': 'training'})
    monkeypatch.setattr(processes, 'is_running', lambda path: path == folder)
    monkeypatch.setattr(
        processes,
        'stop',
        lambda path: atomic_json(
            path / 'metrics.json',
            dict(json.loads((path / 'metrics.json').read_text()), status='stopped'),
        ),
    )
    assert client.post(FLOW + 'runs/pipeline1/stop').is_success
    assert json.loads((workspace / '.runs/ours/metrics.json').read_text())['status'] == 'stopped'
    assert json.loads((workspace / '.runs/unrelated/metrics.json').read_text())['status'] == 'training'


@pytest.fixture
def visual_model(machine, workspace):
    folder = workspace / 'model'
    text = json.loads((folder / 'config.json').read_text())
    (folder / 'config.json').write_text(
        json.dumps({'vision_config': {'hidden_size': 8}, 'text_config': text})
    )
    (folder / 'preprocessor_config.json').write_text('{}')
    return {'model_path': str(folder), 'modality': 'vlm', 'generator': 'colors', 'holdout': 1}


@pytest.mark.parametrize('engine', ['unsloth', 'transformers'])
def test_backend_controls_training_stages(machine, engine, visual_model, workspace):
    from backend.services.pipelines.workflow_plan import Workflow, review

    summary, plan, configs = review(Workflow(**visual_model, backend=engine))
    assert summary['data']['image'].startswith('data:image/png;base64,')
    assert summary['data']['test'] == 1
    assert summary['gpu']['free'] == 20
    assert summary['memory'] <= summary['gpu']['free']
    assert configs['grpo']['stage'] == 'vlm_grpo'
    assert all(c['training_backend'] == engine for c in configs.values())
    assert all(c['freeze_vision_tower'] and c['freeze_projector'] for c in configs.values())
    assert all(c['enable_thinking'] is False for c in plan['stages'].values())
    with pytest.raises(ValueError, match='visual generator'):
        review(Workflow(model_path='model', modality='vlm'))


@pytest.mark.parametrize('engine', ['unsloth', 'transformers'])
def test_workflow_llm_masks(machine, engine):
    from backend.services.pipelines.workflow_plan import Workflow, review

    _, _, cfg = review(Workflow(model_path='model', backend=engine))
    assert cfg['sft']['sft_train_on_completions_only'] is (engine == 'transformers')
    assert cfg['grpo']['llm_grpo_worker_version'] == 1


def test_visual_splits_and_offline_replay(client, visual_model, workspace, monkeypatch):
    from IPython.core.interactiveshell import InteractiveShell
    from PIL import Image

    from backend.services.pipelines.workflow_data import prepare
    from backend.services.pipelines.workflow_plan import Workflow, review

    folder = workspace / 'datasets' / 'pictures'
    folder.mkdir()
    rows = []
    for i, color in enumerate(['red', 'blue', 'yellow', 'red']):
        name = f'{i}.png'
        Image.new('RGB', (64, 64), color).save(folder / name)
        rows.append({'image': name, 'question': 'Color?', 'answer': color})
    rows.append({'image': '3.png', 'question': 'Is it blue?', 'answer': 'No'})
    path = folder / 'set.jsonl'
    path.write_text('\n'.join(map(json.dumps, rows)))
    req = dict(visual_model, dataset_path=str(path))
    summary, plan, _ = review(Workflow(**req))
    assert summary['data']['removed'] == 1
    assert summary['data']['images'] == 3
    result = client.post(
        '/api/training/notebook/workflow?include_data=true', json={'request': req, 'id': summary['id']}
    )
    assert result.is_success, result.text[:500]
    book = result.json()
    info = book['metadata']['studio']
    assert (
        info['embedded_bytes'] > 0 and 'backend/services/pipelines/workflow_vision.py' in info['sha256']
    )
    Image.new('RGB', (64, 64), 'black').save(folder / '3.png')
    with pytest.raises(ValueError, match='changed'):
        prepare(plan, workspace / 'changed')
    path.write_text(json.dumps(dict(rows[0], image='../outside.png')))
    with pytest.raises(ValueError, match='relative image'):
        review(Workflow(**req))
    folder.rename(workspace / 'hidden')
    monkeypatch.chdir(workspace)
    shell = InteractiveShell.instance()
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            shell.run_cell(cell['source']).raise_error()
    data = shell.user_ns['checked'] / 'workflow/data'

    def images(stage):
        return {json.loads(line)['image'] for line in (data / f'{stage}.jsonl').read_text().splitlines()}

    assert images('sft') == images('grpo')
    assert len(images('test')) == 1
    assert not images('sft') & images('test')
    assert all((data / name).is_file() for name in images('test') | images('sft'))


@pytest.mark.parametrize('engine', ['unsloth', 'transformers'])
def test_visual_rollout_catalog(client, visual_model, engine):
    from backend.services.posttraining import REGISTRY

    for key, objective in REGISTRY.items():
        if objective.mode != 'rollout':
            continue
        req = dict(visual_model, backend=engine, algorithm=key, examples=6, generator='counting')
        result = client.post(FLOW + 'plan', json=req)
        assert result.is_success, (key, result.text[:300])
        assert result.json()['stages'] == ['data', 'sft', 'grpo', 'evaluate']


def test_pipeline_library_roundtrip(client, workspace):
    url = FLOW + 'library'
    action = {'modality': 'vla', 'environment': 'grid', 'demonstrations': 12, 'policy_lr': 0.0007}
    text = {'model_path': 'model', 'benchmark': {'tasks': ['arc_easy'], 'limit': 4, 'device': 'cpu'}}
    ids = []
    for req in [action, text]:
        result = client.post(url, json={'name': '  Demo  ', 'request': req})
        assert result.status_code == 200
        ids.append(result.json()['id'])
        assert client.post(url, json={'name': 'demo', 'request': req}).status_code == 409
    (workspace / '.pipelines/library/damaged.json').write_text('{')
    items = {t['id']: t for t in client.get(url).json()}
    assert items[ids[0]]['request']['policy_lr'] == action['policy_lr']
    assert items[ids[1]]['request']['benchmark'] == text['benchmark']
    assert client.get(FLOW + 'runs').json() == []
    for tasks in [[], ['unknown'], ['arc_easy', 'arc_easy']]:
        assert (
            client.post(
                url, json={'name': 'bad', 'request': dict(text, benchmark={'tasks': tasks})}
            ).status_code
            == 422
        )
    assert client.delete(url + '/invalid').status_code == 404
    assert client.delete(url + '/' + ids[0]).is_success
    assert client.delete(url + '/' + ids[0]).status_code == 404
    assert client.get(url).json() == [items[ids[1]]]


def test_action_plan_is_bound_to_simulation_settings(client, workspace):
    req = {'modality': 'vla', 'environment': 'grid', 'demonstrations': 8, 'seed': 13}
    plan = client.post(FLOW + 'plan', json=req).json()
    assert plan['gpu']['name'] == 'CPU'
    assert plan['data']['train'] == 6 and plan['data']['test'] == 2
    assert plan['stages'] == ['data', 'sft', 'grpo', 'evaluate']
    for patch in [{'seed': 14}, {'policy_lr': 0.0003}, {'group': 6}, {'demonstrations': 9}]:
        assert client.post(FLOW + 'start', json={**req, **patch, 'id': plan['id']}).status_code == 409
    for patch in [{'group': 1}, {'environment': 'unknown'}, {'benchmark': {'tasks': ['arc_easy']}}]:
        assert client.post(FLOW + 'plan', json={**req, **patch}).status_code == 422


def test_automatic_benchmark_retry_preserves_adapters_and_comparison(
    client, machine, workspace, monkeypatch
):
    from backend.services import processes
    from backend.services.pipelines import (
        workflow_benchmark,
        workflow_plan,
        workflow_run,
    )

    monkeypatch.setattr(processes, 'launch', lambda *args, **kwargs: None)
    monkeypatch.setattr(workflow_plan, 'check_runtime', lambda: None)
    monkeypatch.setattr(workflow_benchmark, 'check_runtime', lambda: None)
    req = {'model_path': 'model', 'benchmark': {'tasks': ['arc_easy'], 'limit': 2}}
    summary = client.post(FLOW + 'plan', json=req).json()
    assert summary['stages'][-2:] == ['evaluate', 'benchmark']
    assert (
        client.post(
            FLOW + 'start', json=dict(req, id=summary['id'], benchmark={'tasks': ['boolq']})
        ).status_code
        == 409
    )
    key = client.post(FLOW + 'start', json=dict(req, id=summary['id'])).json()['id']
    folder = workspace / '.pipelines' / key
    calls = []

    def train(plan, folder, stage, previous, publish):
        calls.append(stage)
        adapter = folder / stage
        adapter.mkdir()
        (adapter / 'adapter_config.json').write_text('{}')
        (adapter / 'adapter_model.safetensors').write_bytes(b'weights')
        return {'adapter': str(adapter), 'sha256': workflow_run.checksum(adapter)}

    def evaluate(plan, folder, completed, publish):
        calls.append('evaluate')
        report = folder / 'comparison.json'
        report.write_text('{"scores":{"base":0,"grpo":1}}')
        return {'report': str(report), 'scores': {'base': 0, 'grpo': 1}}

    def bench(plan, out, adapter, publish):
        calls.append('benchmark')
        assert adapter == str(folder / 'grpo')
        if out == folder:
            raise RuntimeError('dataset unavailable')
        (out / 'benchmark').mkdir()
        return {'step': 1}

    monkeypatch.setattr(workflow_run, 'train', train)
    monkeypatch.setattr(workflow_run, 'evaluate', evaluate)
    monkeypatch.setattr(workflow_benchmark, 'run', bench)
    with pytest.raises(RuntimeError, match='dataset unavailable'):
        workflow_run.execute(workflow_run.read(folder / 'job.json')['plan'], folder)
    url = FLOW + 'runs/' + key
    assert client.get(url).json()['status'] == 'error'
    retry = client.post(url + '/repeat/benchmark').json()['id']
    new = workspace / '.pipelines' / retry
    job = workflow_run.read(new / 'job.json')
    workflow_run.execute(job['plan'], new, completed=job['reuse'])
    assert calls == ['sft', 'grpo', 'evaluate', 'benchmark', 'benchmark']
    assert job['reuse']['evaluate']['report'] == str(new / 'comparison.json')
    assert (
        client.get(FLOW + 'runs/' + retry).json()['comparison'] == client.get(url).json()['comparison']
    )
    trace = {'event': 'graded', 'task': 'arc_easy', 'output': 'answer'}
    (new / 'benchmark/traces.jsonl').write_text(json.dumps(trace) + '\n')
    endpoint = '/api/lab/benchmarking/workflow_' + retry
    assert client.get(endpoint + '/traces?task=arc_easy').json()['rows'][0]['output'] == 'answer'
    assert client.get(endpoint + '/traces?task=boolq').json()['rows'] == []
    assert client.get(endpoint + '/trace-record?offset=0').json() == trace
    (folder / 'grpo' / 'adapter_model.safetensors').write_bytes(b'changed')
    assert client.post(url + '/repeat/benchmark').status_code == 409


def test_workflow_stop_targets_its_own_action_policy(client, workspace, monkeypatch):
    from backend.paths import atomic_json
    from backend.routes import vla
    from backend.services import processes

    folder = workspace / '.pipelines/pipeline2'
    atomic_json(folder / 'job.json', {'plan': {'modality': 'vla'}})
    atomic_json(folder / 'metrics.json', {'status': 'running', 'stage': 'grpo'})
    monkeypatch.setattr(vla, 'RUNS_DIR', workspace / '.runs')
    stopped = []
    monkeypatch.setattr(processes, 'is_running', lambda path: path == folder)
    monkeypatch.setattr(processes, 'stop', lambda path: stopped.append(path))
    for key in ('vla_mine', 'vla_other'):
        run = vla.RUNS_DIR / key
        root = folder if key == 'vla_mine' else workspace
        atomic_json(
            run / 'config.json',
            {
                'dataset_path': str(root / 'datasets/train.jsonl'),
                'stage': 'vla_sft',
                'experiment_name': 'Pipeline pipeline · VLA',
            },
        )
        atomic_json(run / 'metrics.json', {'status': 'training'})
    assert client.post(FLOW + 'runs/pipeline2/stop').is_success
    assert stopped == [folder, vla.RUNS_DIR / 'vla_mine']
    assert json.loads((stopped[-1] / 'metrics.json').read_text())['status'] == 'stopped'
