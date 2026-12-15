import importlib.util
import json
from pathlib import Path
import threading
import time
from http.server import ThreadingHTTPServer
import pytest
from backend.routes import environments as route
from backend.services.environments.collector import collect,probe
from backend.services.world_data import datasets
from backend.services.vla_data import Demonstrations
from backend.routes.world_models import WorldRequest
from backend.routes.vla import VLATrainingRequest


def settings(**kwargs):
    return route.Collection(episodes=4,max_steps=12,image_size=32,policy='expert',**kwargs).model_dump()


def validate_exports(result):
    common={'action_type':result['action_space']['type'],'action_dim':result['action_space'].get('n',len(result['action_space'].get('low',[]))),'state_dim':result['state_dim'],'image_size':result['image_size']}
    paths=result['dataset_paths']
    world=WorldRequest(**common,sequence_length=1,dataset_path=paths['world_train'],val_data_path=paths['world_val']).model_dump()
    train,val=datasets(world)
    assert not train.ids.intersection(val.ids) and not train.frame_paths.intersection(val.frame_paths)
    vla=VLATrainingRequest(**common,action_horizon=1).model_dump()
    demos=Demonstrations(paths['vla_train'],vla)
    assert len(demos)==sum(len(ep['actions']) for ep in train.episodes)
    for path in (paths['world_train'],paths['world_val']):
        for row in map(json.loads,Path(path).read_text().splitlines()):
            assert len(row['frames'])==len(row['actions'])+1 and row['dones'][-1]
            assert not any(row['dones'][:-1])
    return world,vla


def test_grid_collection_reproducibility_and_training_formats(tmp_path):
    c=settings()
    report=probe(c);assert report['ready'] and report['action_space']['n']==4
    first=collect(c,tmp_path/'a',tmp_path/'a-metrics.json');second=collect(c,tmp_path/'b',tmp_path/'b-metrics.json')
    assert first['returns']==second['returns'] and first['transitions']==second['transitions']
    assert all(reward>0 for reward in first['returns'])
    world,vla=validate_exports(first)
    # Actual forward/backward training using both existing native trainers.
    from backend.services.world_training import train as train_world
    from backend.services.vla_training import train as train_vla
    from homellm.training.vlm_common import MetricsLogger
    world.update(device='cpu',mixed_precision='no',max_steps=2,save_every=2,eval_every=1,batch_size=2,hidden_dim=32,latent_dim=8,output_dir=str(tmp_path/'world-model'))
    train_world(world,tmp_path/'world-metrics.json')
    assert (tmp_path/'world-model/final_model/world.json').is_file()
    vla.update(device='cpu',mixed_precision='no',max_steps=2,save_every=2,eval_every=1,batch_size=2,hidden_dim=32,data_path=first['dataset_paths']['vla_train'],val_data_path=first['dataset_paths']['vla_val'],output_dir=str(tmp_path/'vla-model'))
    train_vla(vla,MetricsLogger(tmp_path/'vla-metrics.json'))
    assert list((tmp_path/'vla-model').rglob('*.safetensors'))


@pytest.fixture
def remote_server():
    spec=importlib.util.spec_from_file_location('environment_demo',Path(__file__).resolve().parents[2]/'scripts/environment-http-demo.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    server=ThreadingHTTPServer(('127.0.0.1',0),module.handler())
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    yield f'http://127.0.0.1:{server.server_port}'
    server.shutdown();server.server_close();thread.join(timeout=2)


@pytest.mark.parametrize('policy', ['expert', 'ngu'])
def test_real_external_http_and_owned_worker_api(client,workspace,remote_server,policy):
    c=settings(adapter='http',base_url=remote_server,name='External grid')
    c['policy'] = policy
    if policy == 'ngu':
        notebook = client.post('/api/environments/ngu/notebook?language=ru', json=c)
        assert notebook.status_code == 200 and remote_server not in notebook.text
    assert client.post('/api/environments/connections',json={key:c[key] for key in ('name','adapter','base_url','env_id')}).status_code==200
    assert client.get('/api/environments/connections').json()['connections'][0]['name']=='External grid'
    report=client.post('/api/environments/probe',json=c)
    assert report.status_code==200 and report.json()['ready'],report.text
    response=client.post('/api/environments/jobs',json=c);assert response.status_code==200,response.text
    run_id=response.json()['run_id'];deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        job=client.get(f'/api/environments/jobs/{run_id}').json()
        if not job['running'] and job['metrics']['status'] in ('completed','error'):break
        time.sleep(.05)
    assert job['metrics']['status']=='completed',(job,(workspace/'.runs'/run_id/'stderr.log').read_text())
    if policy == 'ngu':
        assert job['metrics']['ngu']['updates'] > 0
        assert Path(job['metrics']['ngu']['checkpoint']).is_file()
    validate_exports(job['result'])
    assert client.get(f'/api/environments/jobs/{run_id}/preview').headers['content-type']=='image/png'
    assert len(client.get('/api/environments/jobs').json()['runs'])==1
    assert client.post('/api/environments/jobs/missing/stop').status_code==404


@pytest.mark.parametrize('env_id',['CartPole-v1','Pendulum-v1'])
def test_installed_gymnasium_real_reset_step_and_exports(tmp_path,monkeypatch,env_id):
    pytest.importorskip('gymnasium');pytest.importorskip('pygame')
    monkeypatch.setenv('SDL_VIDEODRIVER','dummy')
    c=route.Collection(adapter='gymnasium',env_id=env_id,episodes=2,max_steps=4,image_size=32).model_dump()
    assert probe(c)['ready']
    result=collect(c,tmp_path/'gym',tmp_path/'metrics.json')
    assert result['transitions']==8
    validate_exports(result)


def test_invalid_connections_actions_and_collection_limits(client):
    for patch in [{'adapter':'http','base_url':'file:///etc/passwd'},{'adapter':'http','base_url':'http://user:secret@localhost:9001'},{'episodes':1000,'max_steps':2000},{'episodes':1,'validation_fraction':.2},{'adapter':'gymnasium','policy':'expert'},{'image_size':96}]:
        assert client.post('/api/environments/jobs',json=patch).status_code==422
    from backend.services.environments.adapters import space,valid_action
    for spec in [{'type':'continuous','low':[float('-inf')],'high':[1]},{'type':'discrete','n':True}]:
        with pytest.raises(ValueError):space(spec)
    with pytest.raises(ValueError):valid_action(True,{'type':'discrete','n':4})
    with pytest.raises(ValueError):valid_action([float('nan')],{'type':'continuous','low':[-1],'high':[1]})


def test_cancel_preserves_valid_episode_boundary_and_closes_adapter(tmp_path,monkeypatch):
    from backend.services.environments.adapters import Grid
    class Tracked(Grid):
        closed=False;steps=0
        def step(self,action):self.steps+=1;return super().step(action)
        def close(self):self.closed=True
    env=Tracked();monkeypatch.setattr('backend.services.environments.collector.create',lambda _:env)
    result=collect(settings(),tmp_path/'cancelled',tmp_path/'metrics.json',lambda:env.steps>=1)
    assert result['stopped'] and result['transitions']==1 and env.closed
    row=json.loads(Path(result['dataset_paths']['world_train']).read_text())
    assert row['dones']==[True] and row['truncated']==[True] and len(row['frames'])==2


def test_vla_success_filter_keeps_episode_split(client, workspace):
    folder = workspace / 'datasets/environments/environment_filter'
    collect(settings(), folder, workspace/'metrics.json')
    for split in ('train', 'val'):
        path = folder / f'world_{split}.jsonl'
        rows = list(map(json.loads, path.read_text().splitlines()))
        path.write_text(''.join(json.dumps(dict(row, success=i==0))+'\n' for i,row in enumerate(rows)))
    body = dict(source=folder.name, instruction='Move to goal', horizon=1, successful_only=True)
    response = client.post('/api/vla/demonstrations', json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data['skipped'] == 2 and data['config']['action_type'] == 'discrete'
    assert data['config']['action_dim'] == 4 and data['validation'] > 0
    (folder/'world_val.jsonl').write_text('')
    assert client.post('/api/vla/demonstrations', json=body).status_code == 400


@pytest.mark.parametrize('name', route.TASKS)
def test_fetch_controller_is_bounded_and_includes_goal(name):
    from PIL import Image
    import numpy as np
    from backend.services.environments.simulation.fetch import Controller
    from backend.services.environments.simulation.contract import valid_action
    controller = Controller(name)
    goal = np.array([1., 0., .4])
    state = np.zeros(10 if 'Reach' in name else 25)
    obs = controller.observe(Image.new('RGB',(16,16)), dict(observation=state, desired_goal=goal, achieved_goal=np.zeros(3)))
    assert obs['state'][-3:] == goal.tolist()
    valid_action(obs['expert_action'], dict(type='continuous', low=[-1.]*4, high=[1.]*4))


def test_truncated_rollouts_bootstrap_in_vla(tmp_path):
    c = settings()
    c.update(max_steps=1)
    result = collect(c,tmp_path/'data',tmp_path/'metrics.json')
    paths = result['dataset_paths']
    rows = list(map(json.loads,Path(paths['vla_train']).read_text().splitlines()))
    worlds = list(map(json.loads,Path(paths['world_train']).read_text().splitlines()))
    assert any(r['truncated'] and not r['done'] for r in rows)
    for row,episode in zip(rows,worlds,strict=True):
        assert row['done'] == episode['terminated'][0]
        assert row['next_image'] == episode['frames'][1]
        assert row['next_state'] == episode['states'][1]
        assert row['reward'] == episode['rewards'][0]
