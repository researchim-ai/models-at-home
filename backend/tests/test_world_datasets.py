import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from backend.services.world_dataset_import import prepare,convert_episode
from backend.services.world_dataset_catalog import dataset_info
from backend.routes import world_models as routes


@pytest.fixture
def source(tmp_path,monkeypatch):
    import imageio.v2 as imageio
    import pyarrow as pa
    import pyarrow.parquet as pq
    import huggingface_hub
    root=tmp_path/'source';root.mkdir()
    info=dict(codebase_version='v2.1',total_episodes=3,fps=10,chunks_size=1000,
        data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
        video_path='videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',features={'observation.image':{'dtype':'video'}})
    files={'meta/info.json':root/'info.json'};files['meta/info.json'].write_text(json.dumps(info))
    rows_by_episode=[]
    for episode in range(3):
        rows=[{'episode_index':episode,'frame_index':i,'timestamp':i/10,'observation.state':[float(i),float(episode)],'action':[float(i+100),float(episode)],'next.reward':float(i),'next.done':i==7} for i in range(8)]
        rows_by_episode.append(rows)
        data=f'data/chunk-000/episode_{episode:06d}.parquet';video=f'videos/chunk-000/observation.image/episode_{episode:06d}.mp4'
        file=root/f'episode_{episode}.parquet';pq.write_table(pa.Table.from_pylist(rows),file);files[data]=file
        file=root/f'episode_{episode}.mp4'
        with imageio.get_writer(file,fps=10) as writer:
            for i in range(8):writer.append_data(np.full((32,32,3),i*25,dtype=np.uint8))
        files[video]=file
    calls=[]
    def fetch(repo_id,name,**kwargs):calls.append(name);return str(files[name])
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',fetch)
    monkeypatch.setattr(huggingface_hub.HfApi,'dataset_info',lambda *a,**k:SimpleNamespace(siblings=[SimpleNamespace(rfilename=name,size=path.stat().st_size) for name,path in files.items()]))
    return files,calls,rows_by_episode


def config(root):return dict(dataset_id='pusht',episodes=2,start_episode=0,max_frames=6,image_size=32,validation_fraction=.2,seed=42,output_dir=str(root))


def test_prepare_alignment_splits_and_preview(client,workspace,source):
    from backend.services.world_data import datasets
    output=workspace/'datasets'/'world_models'/'worlddata_test'
    progress=[];result=prepare(config(output),lambda **p:progress.append(p))
    assert result['train_episodes']==result['validation_episodes']==1
    assert result['frames']==12
    train,val=datasets(result['config'])
    assert not train.ids&val.ids and not train.frame_paths&val.frame_paths
    row=json.loads((output/'train.jsonl').read_text())
    assert len(row['frames'])==6 and len(row['actions'])==5
    assert row['actions'][0][0]==100 and row['actions'][-1][0]==104
    assert row['states'][-1][0]==5 and row['rewards']==[0,1,2,3,4]
    assert row['dones']==[False]*5  # capped clips never fabricate a terminal
    assert len(source[1])==5 and not any('000002' in name for name in source[1])
    assert progress[-1]['completed_episodes']==2
    library=client.get('/api/world-models/datasets/local').json()['datasets'];assert library[0]['config']==result['config']
    preview=client.get('/api/world-models/datasets/worlddata_test/preview').json()
    assert len(preview['frames'])==4 and preview['frames'][0].startswith('data:image/png;base64,')
    assert preview['actions']==row['actions'][:3]


def test_split_seed_is_deterministic(tmp_path,source):
    first=prepare(config(tmp_path/'one'),lambda **_:None)
    second=prepare(config(tmp_path/'two'),lambda **_:None)
    for split in ['train','validation']:
        a=json.loads((tmp_path/'one'/f'{split}.jsonl').read_text())
        b=json.loads((tmp_path/'two'/f'{split}.jsonl').read_text())
        assert a['episode_id']==b['episode_id']


def test_invalid_alignment_and_nonfinite_actions(tmp_path,source):
    rows=source[2][0];video=source[0]['videos/chunk-000/observation.image/episode_000000.mp4']
    rows[1]['frame_index']=3
    with pytest.raises(ValueError,match='contiguous'):convert_episode(rows,video,tmp_path/'frames','frames',dataset_info('pusht'),8,32)
    rows[1]['frame_index']=1;rows[0]['action'][0]=float('nan')
    with pytest.raises(ValueError,match='finite'):convert_episode(rows,video,tmp_path/'frames','frames',dataset_info('pusht'),8,32)


def test_terminal_truncation_and_no_fake_successor(tmp_path,source):
    rows=source[2][0];rows[4]['next.done']=True
    video=source[0]['videos/chunk-000/observation.image/episode_000000.mp4']
    ep=convert_episode(rows,video,tmp_path/'frames','frames',dataset_info('pusht'),8,32)
    assert len(ep['frames'])==6 and len(ep['actions'])==5 and ep['dones'][-1] is True


def test_failure_never_publishes_dataset(tmp_path,source):
    info=json.loads(source[0]['meta/info.json'].read_text());info['fps']=50;source[0]['meta/info.json'].write_text(json.dumps(info))
    out=tmp_path/'bad'
    with pytest.raises(ValueError,match='FPS'):prepare(config(out),lambda **_:None)
    assert not out.exists() and not (tmp_path/'.bad.partial').exists()


def test_catalog_and_supervised_job_validation(client,workspace,monkeypatch):
    catalog=client.get('/api/world-models/datasets/catalog').json()['datasets']
    assert len(catalog)==3 and all(len(d['revision'])==40 and d['source'].startswith('https://huggingface.co/datasets/') for d in catalog)
    assert client.post('/api/world-models/datasets/prepare',json={'dataset_id':'unknown'}).status_code==400
    assert client.post('/api/world-models/datasets/prepare',json={'dataset_id':'pusht','episodes':1}).status_code==422
    assert client.post('/api/world-models/datasets/prepare',json={'dataset_id':'aloha_transfer','episodes':10,'start_episode':45}).status_code==400
    calls=[];monkeypatch.setattr(routes.processes,'launch',lambda *a,**k:calls.append((a,k)))
    result=client.post('/api/world-models/datasets/prepare',json={'dataset_id':'pusht','episodes':2}).json()
    assert calls and calls[0][0][1][1].endswith('world_dataset_worker.py')
    run=workspace/'.runs'/result['run_id'];saved=json.loads((run/'config.json').read_text())
    assert saved['stage']=='world_dataset'
    assert client.get('/api/world-models/runs').json()['runs']==[]
    assert client.get('/api/world-models/datasets/jobs').json()['jobs'][0]['status']=='error'
    monkeypatch.setattr(routes.processes,'is_running',lambda folder:True)
    assert client.post('/api/world-models/datasets/prepare',json={'dataset_id':'pusht'}).status_code==409


def test_preview_cannot_read_frames_outside_dataset(client,workspace):
    root=workspace/'datasets'/'world_models'/'worlddata_escape';root.mkdir(parents=True)
    (root/'manifest.json').write_text('{}')
    (root/'train.jsonl').write_text(json.dumps({'frames':['../../../../secret.png'],'actions':[]}))
    response=client.get('/api/world-models/datasets/worlddata_escape/preview')
    assert response.status_code==400 and 'outside' in response.json()['detail']


def test_cached_lerobot_to_vla_chunks(client, workspace, source, monkeypatch):
    import huggingface_hub
    from backend.services.vla_data import Demonstrations
    from backend.routes.vla import VLATrainingRequest
    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache', lambda *args, **kw: 'cached')
    monkeypatch.setattr(huggingface_hub.HfApi, 'dataset_info', lambda *args, **kw: pytest.fail('unexpected network'))
    output = workspace / 'datasets/world_models/worlddata_test'
    prepare(config(output), lambda **values: None)
    url = '/api/vla/demonstrations'
    request = dict(source=output.name, horizon=3, instruction='Push the T')
    response = client.post(url, json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['train'] == result['validation'] == 2
    params = VLATrainingRequest(**result['config']).model_dump()
    train = Demonstrations(params['dataset_path'], params)
    val = Demonstrations(params['val_data_path'], params)
    assert train.rows[0]['episode_id'] != val.rows[0]['episode_id']
    assert [r['state'][0] for r in train.rows] == [0, 2]
    assert train.rows[1]['actions'][:, 0].tolist() == [102, 103, 104]
    for patch in [dict(horizon=6), dict(source='worlddata_../test'), dict(instruction=' ')]:
        assert client.post(url, json={**request, **patch}).status_code == 400
    (output/'validation.jsonl').write_bytes((output/'train.jsonl').read_bytes())
    assert client.post(url, json=request).status_code == 400
    assert len(list(output.glob('vla_*'))) == 1
