import json

import pytest

from backend.routes.lab import SeriesRequest
from backend.services.lab import queue, series


def request(root, **kw):
    data = root / 'tiny.jsonl'
    data.write_text('{"prompt":"color?","answer":"red"}\n')
    payload = dict(stage='grpo', model_path='test/model', dataset_path=str(data), mixed_precision='no')
    payload.update(kw.pop('payload', {}))
    args = dict(kind='llm', payload=payload, algorithms=['grpo','dapo'], learning_rates=[1e-5], seeds=[42,43])
    return SeriesRequest(**{**args, **kw})


def test_preview_matches_atomic_submission(tmp_path):
    kwargs = dict(sample_size=3, tasks=['hellaswag'])
    preview = series.plan(tmp_path, request(tmp_path, **kwargs))
    assert preview['jobs'] == 6 and not (tmp_path/'.lab').exists()
    result = series.plan(tmp_path, request(tmp_path, preview=False, **kwargs))
    assert result['variants'] == preview['variants']
    state = queue.state(tmp_path)
    assert not state['enabled']
    for parent, child in zip(state['entries'][::2],state['entries'][1::2]):
        assert child['depends_on'] == parent['id']
        assert parent['payload']['seed'] == parent['variant']['seed']
        assert parent['payload']['grpo_learning_rate'] == 1e-5


@pytest.mark.parametrize('bad', [
    dict(algorithms=['grpo','dpo']),dict(algorithms=['grpo','unknown']),
    dict(tasks=['unknown']),dict(seeds=[1,1]),dict(seeds=[-1]),
    dict(payload=dict(resume_from_checkpoint='/tmp')),
    dict(tasks=['hellaswag'],payload=dict(tuning_method='lora',merge_lora=False)),
])
def test_bad_series_is_atomic(tmp_path,bad):
    with pytest.raises(ValueError):
        series.plan(tmp_path, request(tmp_path, preview=False, **bad))
    assert not queue.state(tmp_path)['entries']


def test_vlm_seed(tmp_path):
    req = request(tmp_path, kind='vlm', resource='cuda', payload=dict(stage='vlm_grpo'), preview=False)
    series.plan(tmp_path, req)
    assert [r['payload']['seed'] for r in queue.state(tmp_path)['entries']] == [42,43,42,43]


def test_snapshot_dispatch_and_stats(tmp_path,monkeypatch):
    result = series.plan(tmp_path,request(tmp_path,preview=False,algorithms=['grpo'],tasks=['hellaswag']))
    state = queue.state(tmp_path)
    first, child, second, other = state['entries']
    state['enabled'] = True
    child['priority'] = 1
    first.update(status='running',run_id='first')
    second.update(status='stopped')
    run = tmp_path/'.runs'/'first'
    run.mkdir(parents=True)
    folder = tmp_path/'out'/'first'
    (folder/'final_model').mkdir(parents=True)
    (run/'config.json').write_text(json.dumps(dict(output_dir=str(folder))))
    (run/'metrics.json').write_text(json.dumps(dict(status='completed', policy_stats=dict(history=[dict(step=1,reward=.5)]))))
    queue.write(tmp_path,state)
    monkeypatch.setattr(queue,'admission',lambda *args:(True,''))
    cls,_ = queue.adapter('benchmarking')
    calls = []
    def start(req):
        calls.append(req.model_path)
        return dict(run_id='bench')
    monkeypatch.setattr(queue,'adapter',lambda kind:(cls,start))
    queue.tick(tmp_path)
    assert calls == [str(folder/'final_model')]
    queue.tick(tmp_path)
    assert queue.state(tmp_path)['entries'][3]['status'] == 'error'
    assert series.report(tmp_path,result['series_id'])['summary'][0]['mean'] == .5
    with pytest.raises(ValueError,match='dependent'):
        queue.change(tmp_path,first['id'],'archive')


@pytest.mark.parametrize('kind,architecture', [('world','latent_gru'), ('vla','native_vla')])
def test_control_series(tmp_path,kind,architecture):
    data = tmp_path / 'actions.jsonl'
    data.write_text('{}\n')
    req = SeriesRequest(kind=kind, algorithms=[architecture], payload=dict(dataset_path=str(data)),
                        seeds=[3,4],learning_rates=[.001],preview=False)
    result = series.plan(tmp_path,req)
    assert result['jobs'] == 2
    assert [r['payload']['seed'] for r in queue.state(tmp_path)['entries']] == [3,4]


def test_best_requires_the_selected_runs_export(tmp_path):
    run = tmp_path/'.runs'/'proof'
    run.mkdir(parents=True)
    folder = tmp_path/'out'/'proof'
    best = folder/'best-step-0'
    best.mkdir(parents=True)
    (run/'config.json').write_text(json.dumps(dict(output_dir=str(folder))))
    parent = dict(status='completed',run_id='proof')
    child = dict(snapshot='best',payload={})
    with pytest.raises(ValueError,match='best checkpoint'):
        series.resolve_snapshot(tmp_path,child,parent)
    other = tmp_path/'out'/'different'/'best-step-1'
    other.mkdir(parents=True)
    for path in (other,best):
        (run/'metrics.json').write_text(json.dumps(dict(policy_stats=dict(best_path=str(path)))))
        if path == other:
            with pytest.raises(ValueError,match='unavailable'):
                series.resolve_snapshot(tmp_path,child,parent)
        else:
            assert series.resolve_snapshot(tmp_path,child,parent)
            assert child['payload']['model_path'] == str(best)


def test_failed_benchmark_results_excluded_from_statistics(tmp_path):
    req = request(tmp_path,algorithms=['grpo'],tasks=['arc_easy'],preview=False)
    result = series.plan(tmp_path,req)
    state = queue.state(tmp_path)
    for i, status in enumerate(['completed','partial']):
        child = state['entries'][2*i+1]
        child.update(status='completed',run_id=status)
        artifacts = tmp_path/'.runs'/status/'artifacts'
        artifacts.mkdir(parents=True)
        scores = [dict(benchmark='arc_easy',task='arc_easy',metric='acc',value=float(i))]
        (artifacts/'result.json').write_text(json.dumps(dict(status=status,rows=scores,partial_run=True)))
    queue.write(tmp_path,state)
    report = series.report(tmp_path,result['series_id'])
    assert report['rows'][-1]['partial']
    assert report['summary'][0]['mean'] == 0 and report['summary'][0]['count'] == 1


def test_compare_offline_methods(tmp_path):
    data = tmp_path/'transitions.jsonl'
    data.write_text('{}')
    algorithms = ['bc','awac','iql','cql']
    req=SeriesRequest(kind='vla',payload=dict(dataset_path=str(data),action_horizon=1,action_type='discrete'),
        algorithms=algorithms,learning_rates=[.001],seeds=[1],preview=False)
    series.plan(tmp_path,req)
    assert [r['payload']['offline_method'] for r in queue.state(tmp_path)['entries']] == algorithms


def graph_request(root):
    from copy import deepcopy
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / 'examples/model-builder/looped-transformer.json'
    graph = json.loads(example.read_text())
    short = deepcopy(graph)
    loop = next(b for b in short['blocks'] if b['type'] == 'loop')
    loop['params'].update(iterations=2, eval_iterations=2)
    train, valid = root / 'train.txt', root / 'valid.txt'
    train.write_text('training')
    valid.write_text('validation')
    return SeriesRequest(
        kind='llm', resource='cpu', algorithms=['blueprint'], seeds=[1, 2],
        learning_rates=[.001], architectures=[dict(name='Short', blueprint=short)],
        payload=dict(stage='pretrain', model_type='blueprint', model_blueprint_spec=graph,
                     tokenizer_path='shared', dataset_path=str(train), val_data_path=str(valid),
                     seq_len=32, mixed_precision='no'),
    )


def test_graph_pairing_and_report(tmp_path):
    req = graph_request(tmp_path)
    preview = series.plan(tmp_path, req)
    req.preview = False
    result = series.plan(tmp_path, req)
    assert result['variants'] == preview['variants']
    assert result['jobs'] == 4
    state = queue.state(tmp_path)
    assert [r['variant']['seed'] for r in state['entries']] == [1, 1, 2, 2]
    for i, entry in enumerate(state['entries']):
        assert entry['variant']['baseline'] == (i % 2 == 0)
        assert not entry['payload']['model_blueprint']
        assert entry['series_files'] == state['entries'][0]['series_files']
        entry.update(status='completed', run_id=f'run{i}')
        path = tmp_path / '.runs' / entry['run_id']
        path.mkdir(parents=True)
        metrics = dict(current_val_loss=[2., 1.5, 1., 1.2][i], val_steps_history=[2 if i < 3 else 3])
        (path / 'metrics.json').write_text(json.dumps(metrics))
    queue.write(tmp_path, state)
    report = series.report(tmp_path, result['series_id'])
    assert len(report['architectures']) == 2
    assert [r.get('loss_delta') for r in report['rows']] == [None, -.5, None, None]
    assert report['files']['val_data_path']['path'] == str(tmp_path / 'valid.txt')


@pytest.mark.parametrize('bad', ['duplicate', 'same_file', 'context', 'subset', 'size'])
def test_bad_graph_series_never_enqueued(tmp_path, bad):
    req = graph_request(tmp_path)
    req.preview = False
    if bad == 'duplicate':
        req.architectures[0].blueprint = req.payload['model_blueprint_spec']
    elif bad == 'same_file':
        req.payload['val_data_path'] = req.payload['dataset_path']
    elif bad == 'context':
        req.architectures[0].blueprint['max_position_embeddings'] = 16
    elif bad == 'subset':
        req.sample_size = 1
    else:
        req.seeds = list(range(17))
    with pytest.raises(ValueError):
        series.plan(tmp_path, req)
    assert not queue.state(tmp_path)['entries']


def test_graph_changed_dataset_blocks_dispatch(tmp_path, monkeypatch):
    req = graph_request(tmp_path)
    req.preview = False
    series.plan(tmp_path, req)
    state = queue.state(tmp_path)
    state['enabled'] = True
    queue.write(tmp_path, state)
    (tmp_path / 'valid.txt').write_text('new content')
    monkeypatch.setattr(queue, 'admission', lambda *args: (True, ''))
    monkeypatch.setattr(queue, 'adapter', lambda kind: (None, None))
    queue.tick(tmp_path)
    entry = queue.state(tmp_path)['entries'][0]
    assert entry['status'] == 'error'
    assert 'data changed' in entry['reason']
