"""Contracts for managed official agent harnesses, no synthetic benchmark scores."""
import json
from pathlib import Path
import pytest
from pydantic import ValidationError
from backend.routes import lab
from backend.services.agent_benchmarking import runtime,worker
from backend.paths import atomic_json


def config(**kw):return {'benchmark':'arc_agi_3','policy_model':'local-model',**kw}

def test_agent_request_requires_explicit_tau_user_and_safe_identifiers():
 for kw in [{'benchmark':'tau_bench_20'},{'policy_url':'file:///tmp/model'},{'task_ids':['*']},{'task_ids':['hello; rm -rf /']},{'policy_url':'http://name:secret@localhost/v1'}]:
  with pytest.raises(ValidationError):lab.AgentBenchmarkRequest(**config(**kw))
 c=lab.AgentBenchmarkRequest(**config(benchmark='tau_bench_20',user_model='user-model'))
 assert c.language=='all' and c.limit==1


def test_agent_install_and_start_use_owned_workers(client,workspace,monkeypatch):
 captured=[];monkeypatch.setattr(lab,'launch',lambda kind,c:(captured.append((kind,c)) or {'run_id':'lab_agent'}))
 r=client.post('/api/lab/agent-benchmarking/install',json={'benchmark':'swe_pro_v2'});assert r.status_code==200
 assert captured[0][0]=='agent_benchmark_setup'
 monkeypatch.setattr(runtime,'preflight',lambda *a:{'ready':False,'checks':[{'name':'Runtime','ready':False,'detail':'missing'}]})
 assert client.post('/api/lab/agent-benchmarking/start',json=config()).status_code==400
 assert len(captured)==1
 monkeypatch.setattr(runtime,'preflight',lambda *a:{'ready':True})
 assert client.post('/api/lab/agent-benchmarking/start',json=config()).status_code==200
 assert captured[-1][0]=='agent_benchmark' and captured[-1][1]['benchmark']=='arc_agi_3'


def test_catalog_contains_only_approved_pinned_harnesses(client):
 r=client.get('/api/lab/agent-benchmarking/catalog');assert r.status_code==200
 assert {s['id'] for s in r.json()['benchmarks']}==set(runtime.SPECS)
 assert runtime.TAU_SHA and len(runtime.SWE_SHA)==40


def test_agent_trace_artifacts_use_owned_run_guard(client,workspace):
 from backend.services.benchmarking.traces import Writer
 run=workspace/'.runs/lab_agent';run.mkdir(parents=True);atomic_json(run/'config.json',{'task':'agent_benchmark','benchmark':'arc_agi_3'})
 writer=Writer(run/'artifacts');writer.write({'event':'agent_step','task':'arc_agi_3','output':'{"action":"ACTION1"}'});writer.close()
 assert client.get('/api/lab/benchmarking/lab_agent/traces').status_code==200
 assert client.get('/api/lab/jobs/lab_agent/download?artifact=traces').status_code==200
 assert client.get('/api/lab/benchmarking/lab_agent/trace-record?offset=0').json()['event']=='agent_step'


def test_harbor_infrastructure_errors_are_unscored_not_wrong_answers(tmp_path):
 for i,row in enumerate([
  {'task_name':'pass','verifier_result':{'rewards':{'reward':1.0}}},
  {'task_name':'wrong','verifier_result':{'rewards':{'reward':0.0}}},
  {'task_name':'broken','verifier_result':{'rewards':{'reward':0.0}},'exception_info':{'error':'Docker failed'}},
  {'task_name':'missing','verifier_result':None},
 ]):
  p=tmp_path/str(i);p.mkdir();atomic_json(p/'result.json',row)
 rows={r['task_id']:r for r in worker.trial_rows(tmp_path)}
 assert rows['pass']['reward']==1 and rows['wrong']['reward']==0
 assert rows['broken']['reward'] is None and rows['missing']['valid'] is False


def test_agent_credentials_redacted_from_results(monkeypatch):
 monkeypatch.setenv('MAH_AGENT_POLICY_TOKEN','fixture-secret')
 assert worker.clean({'api_key':'fixture-secret','text':'Bearer fixture-secret','nested':[{'authorization':'x'}]})=={'text':'Bearer [redacted]','nested':[{}]}


def test_agent_queue_uses_same_validated_contract():
 from backend.services.lab.queue import validate
 c=validate('agent_benchmark',config());assert c['benchmark']=='arc_agi_3'
 with pytest.raises(ValueError):validate('agent_benchmark',{**config(),'shell_command':'oops'})


def test_unscored_agent_suite_is_not_reported_as_completed(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'status', lambda *args: {'ready': True})
    monkeypatch.setattr(runtime, 'command', lambda *args: None)
    config = {'benchmark':'terminal_bench_41', 'workspace_root':str(tmp_path), 'timeout_seconds':300}
    path = tmp_path / 'result.json'
    atomic_json(path, {'status':'completed', 'metrics':{'valid_trials':0}, 'trials':[{'valid':False}]})
    with pytest.raises(ValueError, match='No valid trials'):
        runtime.run(config, tmp_path, lambda _: None, lambda: False)
    assert json.loads(path.read_text())['status'] == 'error'
    atomic_json(path, {'status':'completed', 'metrics':{'valid_trials':1, 'resolution_rate':0.0}})
    assert runtime.run(config, tmp_path, lambda _: None, lambda: False)['status'] == 'completed'


def test_terminal_manifest_filters_before_limit_and_normalizes_short_names(monkeypatch):
    from backend.services.agent_benchmarking.requirements import terminal_ids, terminal_checks, RESOURCES
    assert len(RESOURCES) == 66
    assert sum(bool(row[3]) for row in RESOURCES.values()) == 3
    c = lab.AgentBenchmarkRequest(**config(benchmark='terminal_bench_41',
        task_ids=['session-window-debug', 'vllm-deepseek-streaming'])).model_dump()
    assert c['task_ids'][0] == 'terminal-bench/session-window-debug'
    assert terminal_ids(c) == ['terminal-bench/vllm-deepseek-streaming']
    monkeypatch.setattr(runtime.subprocess, 'run', lambda *a, **kw: pytest.fail('CPU tasks must not probe GPU'))
    assert all(r['ready'] for r in terminal_checks(c, 20))
    assert not all(r['ready'] for r in terminal_checks({**c, 'memory_gib': 1}, 20))
    for ids in [['does-not-exist'], ['session-window-debug', 'terminal-bench/session-window-debug']]:
        with pytest.raises(ValidationError):
            lab.AgentBenchmarkRequest(**config(benchmark='terminal_bench_41', task_ids=ids))


def test_explicit_h100_tasks_check_model_and_toolkit(monkeypatch):
    from backend.services.agent_benchmarking.requirements import terminal_checks
    from types import SimpleNamespace
    c = dict(task_ids=['terminal-bench/math-eval-grader'], limit=1, cpus=8, memory_gib=16)
    for gpu, docker, ready in [('RTX 3090', 'nvidia', False), ('H100', 'runc', False), ('H100', 'nvidia', True)]:
        monkeypatch.setattr(runtime.subprocess, 'run', lambda args, **kw:
                            SimpleNamespace(stdout=docker if args[0]=='docker' else gpu))
        assert all(r['ready'] for r in terminal_checks(c, 40)) is ready


def test_terminal_install_has_no_swe_dependency(tmp_path, monkeypatch):
    from backend.services.agent_benchmarking import requirements
    from backend.services import runtime_environment
    calls = []
    monkeypatch.setattr(runtime, 'checkout', lambda *a: pytest.fail('unexpected checkout'))
    monkeypatch.setattr(runtime, 'command', lambda args, *a: calls.append(args))
    monkeypatch.setattr(runtime, 'package_issues', lambda identifier: [])
    monkeypatch.setattr(runtime_environment, 'pip_install_command', lambda packages: packages)
    monkeypatch.setattr(runtime_environment, 'package_install_lock', __import__('contextlib').nullcontext)
    monkeypatch.setattr(runtime.subprocess, 'check_output', lambda *a, **kw:'[3,12]')
    runtime.install(dict(benchmark='terminal_bench_41',workspace_root=tmp_path),
                    tmp_path/'result.json', lambda _: None, lambda: False)
    assert calls[0] == ['harbor==0.27.0']
    assert 'minisweagent' not in calls[-1][-1]
    assert not runtime.status(tmp_path, 'swe_pro_v2')['ready']
    monkeypatch.setattr(requirements.metadata, 'version', lambda _: '0.26')
    assert requirements.package_issues('terminal_bench_41')


def test_scope_accounts_for_selectors_without_limit():
    from backend.services.agent_benchmarking.requirements import subset
    c = dict(benchmark='swe_pro_v2', swe_subset='full', limit=None, task_ids=[])
    assert not subset(c)
    assert subset({**c, 'swe_subset':'hard51'})
    assert subset({**c, 'task_ids':['a']})
    assert subset({**c, 'benchmark':'arc_agi_3'})


def test_swe_regrade_cannot_turn_a_container_crash_into_a_wrong_answer():
    original = [{'task_id':'a', 'valid':False, 'infrastructure_error':'Docker failure'}]
    replay = [{'task_id':'a', 'valid':True, 'reward':0.0}]
    result, = worker.checked_regrade(original, replay)
    assert not result['valid'] and result['reward'] is None
    assert worker.checked_regrade(replay, replay) == replay
    with pytest.raises(ValueError, match='task sets differ'):
        worker.checked_regrade(original, replay * 2)
