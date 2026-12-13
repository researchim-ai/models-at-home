from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import pytest
from backend.routes.environments import DataRequest
from backend.services.environments.interactive import rollouts,model_action


def test_generation_request_bounds_and_separate_runtime_errors(client,workspace,monkeypatch):
    for patch in [dict(generator='textarena',limit=100,rollout_steps=64),dict(generator='textarena',textarena_game='Nim-v0',policy_mode='baseline'),dict(generator='textarena',policy_mode='model',policy_model=''),dict(generator='textarena',policy_mode='model',policy_model='x',policy_url='http://user:password@localhost:8080/v1'),dict(generator='reasoning-core',core_task='../../code'),dict(generator='reasoning-gym',reasoning_task='nonexistent'),dict(generator='reasoning-core',difficulty=3)]:
        assert client.post('/api/environments/data/jobs',json={'mode':'generate',**patch}).status_code==422
    monkeypatch.setenv('MAH_ENVIRONMENTS_PYTHON',str(workspace/'missing-python'))
    before=set((workspace/'.runs').glob('*'))
    response=client.post('/api/environments/data/jobs',json={'mode':'generate'})
    assert response.status_code==400 and 'MAH_ENVIRONMENTS_PYTHON' in response.text
    assert set((workspace/'.runs').glob('*'))==before
    report=client.get('/api/environments/data/catalog?refresh=true').json()
    assert all(not provider['available'] for provider in report['providers'])
    assert len(report['reasoning_tasks'])==14 and len(report['core_tasks'])==9 and len(report['textarena_games'])==3


def test_runtime_selection_preserves_seed_and_hides_worker_gpu(client,workspace,monkeypatch):
    from backend.services import processes
    calls=[];monkeypatch.setenv('MAH_ENVIRONMENTS_PYTHON',sys.executable)
    monkeypatch.setattr(processes,'launch',lambda *args,**kwargs:calls.append((args,kwargs)))
    response=client.post('/api/environments/data/jobs',json={'mode':'generate','generator':'arithmetic','seed':123})
    assert response.status_code==200 and calls[0][0][1][0]==sys.executable
    assert calls[0][1]['env']['PYTHONHASHSEED']=='123' and calls[0][1]['env']['CUDA_VISIBLE_DEVICES']==''


def test_textarena_keeps_real_outcome_metadata_and_truncation(tmp_path,monkeypatch):
    class Env:
        closed=False;done=True
        def reset(self,**kwargs):assert kwargs['num_players']==2
        def get_observation(self):return 0,'Visible board. Available Moves: [2], [5]'
        def step(self,action):assert action in ('[2]','[5]');return self.done,{}
        def close(self):self.closed=True;return ({0:1.,1:-1.} if self.done else None),{}
    env=Env();monkeypatch.setitem(sys.modules,'textarena',SimpleNamespace(make=lambda **_:env))
    c=DataRequest(mode='generate',generator='textarena',limit=1,rollout_steps=1,validation_fraction=0).model_dump()
    rows=list(rollouts(c,tmp_path));assert env.closed and len(rows[0]['trajectories'])==1
    meta=rows[0]['trajectories'][0]['environment_metadata'];assert meta['terminated'] and meta['reward']==1 and not meta['truncated']
    child=tmp_path/'truncated';child.mkdir();env.done=False
    rows=list(rollouts(c,child));assert rows[0]['trajectories']==[]
    raw=json.loads((child/'rollouts.jsonl').read_text())
    assert raw['truncated'] and not raw['terminated']
    assert raw['trajectories'][0]['environment_metadata']['reward'] is None


def test_model_policy_http_shape_and_incomplete_completion_rejected(tmp_path):
    state={'finish_reason':'stop','requests':[]}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def do_POST(self):
            state['requests'].append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            payload=json.dumps({'choices':[{'message':{'content':'[4]'},'finish_reason':state['finish_reason']}]}).encode()
            self.send_response(200);self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        c=DataRequest(mode='generate',generator='textarena',limit=1,policy_mode='model',policy_model='local-model',policy_url=f'http://127.0.0.1:{server.server_port}/v1').model_dump()
        assert model_action(c,'Visible board')=='[4]'
        assert state['requests'][0]['model']=='local-model' and state['requests'][0]['messages'][-1]['content']=='Visible board'
        state['finish_reason']='length'
        with pytest.raises(ValueError,match='token limit'):model_action(c,'Visible board')
        with pytest.raises(ValueError,match='200 KB'):model_action(c,'x'*200001)
    finally:server.shutdown();server.server_close();thread.join(timeout=2)
