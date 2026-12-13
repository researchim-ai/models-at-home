import pytest
from backend.routes import world_play as route


def test_play_validation_and_stale_sessions(client):
    assert client.post('/api/world-models/play/start',json={'model_id':'genie4'}).status_code==422
    assert client.post('/api/world-models/play/start',json={'model_id':'diamond_atari','game':'Pong'}).status_code==400
    assert client.post('/api/world-models/play/step',json={'session_id':'a'*32,'keys':['exec']}).status_code==422
    with pytest.raises(ValueError):route.StepRequest(session_id='a'*32,action=float('nan'))
    assert client.post('/api/world-models/play/step',json={'session_id':'a'*32}).status_code==410
    assert client.post('/api/world-models/play/reset',json={'session_id':'a'*32,'spawn':99}).status_code==422
    assert client.get('/api/world-models/play/status').json()['session_id'] is None


def test_play_uses_embedded_worker_contract(client,monkeypatch):
    captured=[]
    def start(python,cwd,env,c):captured.append(c);return {'session_id':'b'*32,'frame':'data:image/png;base64,x','step':0}
    monkeypatch.setattr(route.service,'start',start)
    r=client.post('/api/world-models/play/start',json={'model_id':'diamond_atari','gpu_ids':[0]})
    assert r.status_code==200 and captured[0]['game']=='Breakout'
    assert 'upsample' not in captured[0] and 'runtime_path' not in captured[0]


def test_removed_model_cannot_be_started_or_downloaded(client):
    assert client.post('/api/world-models/play/start',json={'model_id':'diamond_csgo'}).status_code==422
    assert client.post('/api/world-models/foundation/download',json={'model_id':'diamond_csgo','task':'local_play'}).status_code==422
    assert client.post('/api/models/downloads',json={'world_model_id':'diamond_csgo'}).status_code==400
