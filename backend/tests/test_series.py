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
