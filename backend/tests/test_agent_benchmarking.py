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
