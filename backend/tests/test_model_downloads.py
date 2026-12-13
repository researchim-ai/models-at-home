import json
import threading
import time
from types import SimpleNamespace
from pathlib import Path
import pytest
from backend.services import model_downloads as downloads


def finish(root, id):
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        state=downloads.get(root,id)
        if state['status'] not in ('queued','downloading'):return state
        time.sleep(.01)
    raise AssertionError(state)


@pytest.fixture
def hub(tmp_path,monkeypatch):
    import huggingface_hub
    files={'config.json':b'{"model_type":"test"}','model.safetensors':b'weights'}
    calls=[]
    def info(self,repo_id,**kwargs):
        return SimpleNamespace(sha='abc123',siblings=[SimpleNamespace(rfilename=name,size=len(data)) for name,data in files.items()])
    def download(repo_id,filename,revision):
        calls.append((repo_id,filename,revision))
        dest=tmp_path/'cache'/'snapshots'/revision/filename
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(files[filename]);return str(dest)
    monkeypatch.setattr(huggingface_hub.HfApi,'model_info',info)
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',download)
    return files,calls


def test_download_cache_and_missing_file_retry(client,workspace,hub):
    r=client.post('/api/models/downloads',json={'repo_id':'test/policy'});assert r.status_code==200
    id=r.json()['id'];state=finish(workspace,id)
    assert state['status']=='ready' and state['completed_files']==2
    assert state['completed_bytes']==state['total_bytes']
    assert len(hub[1])==2
    catalog=client.get('/api/models/local').json()['models']
    assert any(row.get('cache_managed') and row['path']==state['path'] for row in catalog)
    # Persisted completion is reusable, including after the process registry is lost.
    downloads._jobs.pop((str(workspace.resolve()),id))
    assert client.post('/api/models/downloads',json={'repo_id':'test/policy'}).json()['status']=='ready'
    assert len(hub[1])==2
    (Path(state['path'])/'model.safetensors').unlink()
    assert client.post('/api/models/downloads',json={'repo_id':'test/policy','start':False}).json()['status']=='missing'
    client.post('/api/models/downloads',json={'repo_id':'test/policy'})
    assert finish(workspace,id)['status']=='ready' and len(hub[1])==4


def test_deduplicate_and_cancel(client,workspace,hub,monkeypatch):
    import huggingface_hub
    original=huggingface_hub.hf_hub_download
    entered=threading.Event();release=threading.Event()
    def block(*args,**kwargs):
        entered.set();assert release.wait(4);return original(*args,**kwargs)
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',block)
    first=client.post('/api/models/downloads',json={'repo_id':'test/slow'}).json()
    assert entered.wait(2)
    try:
        second=client.post('/api/models/downloads',json={'repo_id':'test/slow'}).json()
        assert second['id']==first['id']
        assert client.post(f"/api/models/downloads/{first['id']}/cancel").status_code==200
    finally:release.set()
    assert finish(workspace,first['id'])['status']=='cancelled'
    assert len(hub[1])==1
    assert not (workspace/'.downloads'/f"{first['id']}.json").exists()


def test_auth_error_and_retry(client,workspace,hub,monkeypatch):
    import huggingface_hub
    original=huggingface_hub.HfApi.model_info
    class Denied(Exception):response=SimpleNamespace(status_code=403)
    def denied(*args,**kwargs):raise Denied('secret signed URL')
    monkeypatch.setattr(huggingface_hub.HfApi,'model_info',denied)
    job=client.post('/api/models/downloads',json={'repo_id':'test/gated'}).json()
    state=finish(workspace,job['id'])
    assert state['status']=='error' and 'HF_TOKEN' in state['error'] and 'secret' not in state['error']
    monkeypatch.setattr(huggingface_hub.HfApi,'model_info',original)
    client.post('/api/models/downloads',json={'repo_id':'test/gated'})
    assert finish(workspace,job['id'])['status']=='ready'


def test_world_plans_and_local_path(client,workspace,hub):
    atari=downloads.plan(world_model_id='diamond_atari',game='Pong')
    cosmos=downloads.plan(world_model_id='cosmos3_edge')
    assert atari['patterns']==['atari_100k/models/Pong.pt']
    assert 'transformer/*' in cosmos['patterns']
    local=workspace/'models'/'local';local.mkdir(parents=True)
    assert client.post('/api/models/downloads',json={'repo_id':'models/local'}).json()['local']
    assert not hub[1]
    assert client.post('/api/models/downloads',json={'world_model_id':'invalid'}).status_code==400
    assert client.post('/api/models/downloads',json={'repo_id':'../escape'}).status_code==400


def test_world_files_are_filtered(client,workspace,hub):
    hub[0].clear();hub[0].update({'atari_100k/models/Pong.pt':b'pong','atari_100k/models/Breakout.pt':b'breakout','csgo/model.pt':b'large'})
    job=client.post('/api/models/downloads',json={'world_model_id':'diamond_atari','game':'Pong'}).json()
    state=finish(workspace,job['id'])
    assert state['status']=='ready' and state['total_files']==1
    assert [c[1] for c in hub[1]]==['atari_100k/models/Pong.pt']


def test_corrupt_download_never_becomes_ready(client,workspace,hub,monkeypatch):
    import huggingface_hub
    original=huggingface_hub.hf_hub_download
    def broken(*args,**kwargs):
        result=original(*args,**kwargs);Path(result).write_bytes(b'');return result
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',broken)
    job=client.post('/api/models/downloads',json={'repo_id':'test/broken'}).json()
    assert finish(workspace,job['id'])['status']=='error'
    assert not (workspace/'.downloads'/f"{job['id']}.json").exists()


def test_insufficient_disk_never_downloads(client,workspace,hub,monkeypatch):
    import shutil
    monkeypatch.setattr(shutil,'disk_usage',lambda _:SimpleNamespace(free=0))
    job=client.post('/api/models/downloads',json={'repo_id':'test/no-disk'}).json()
    state=finish(workspace,job['id'])
    assert state['status']=='error' and 'disk space' in state['error']
    assert not hub[1]
