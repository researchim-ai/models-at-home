import json
from pathlib import Path
import time

import pytest
from backend.services.selection.core import Settings, select
from backend.services.selection.worker import run,check


def settings(**kw):
    return Settings(**{'method':'best_of_n','dataset':'unused',**kw})


def test_ties_threshold_duplicates_and_reward_components():
    c = settings(recipe={'terms':[dict(id='token_f1',weight=1)]},threshold=.5)
    result = select(c,['','red',' red ','blue','pink'],'red blue')
    assert [r['reason'] for r in result] == ['empty','','duplicate','tie','below_threshold']
    assert result[1]['parts'][0]['contribution']==pytest.approx(2/3)
    c.method = 'rejection'
    assert [x['answer'] for x in select(c,['blue','red','red'],'red blue') if not x['reason']]==['blue','red']
    assert select(settings(),['no'],'yes')[0]['reason']=='below_threshold'


def test_star_retries_and_masks_hint(tmp_path):
    data = tmp_path/'data'
    data.write_text('{"prompt":"2+2","reference":"4"}\n')
    calls, fits = [],[]
    class Fake:
        def generate(self,prompt,hint=None):
            calls.append(hint)
            if len(calls)==1:
                return ['FINAL: 4','x\nFINAL: 5','PRIVATE_HINT: 4\nFINAL: 4']
            return ['Two pairs make four.\nFINAL: 4']
        def fit(self,dataset,output):
            fits.append(json.loads(dataset.read_text())['messages'])
            return 1.
    stats = run(settings(method='star',dataset=str(data),source='generate',model='test'),tmp_path,Fake())
    assert calls==[None,'4',None]
    assert [h['hinted'] for h in stats['history']]==[1,0]
    assert fits[0]==fits[1]==[dict(role='user',content='2+2'),dict(role='assistant',content='Two pairs make four.\nFINAL: 4')]


@pytest.mark.parametrize('bad',[{},dict(prompt='q',reference='a',candidates='a'),
                                dict(prompt='q',reference='',candidates=['a'])])
def test_bad_row_rejected(tmp_path,bad):
    data = tmp_path/'data'
    data.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='line 1'):
        check(settings(dataset=str(data)))


def test_api_selection_and_export(client,workspace):
    data = workspace/'answers.jsonl'
    data.write_text('{"prompt":"a","reference":"1","candidates":["0","1"]}\n'
                    '{"prompt":"b","reference":"2","candidates":["3"]}\n')
    cfg = dict(method='best_of_n',dataset=str(data))
    url = '/api/training/selection'
    assert len(client.get(url+'/methods').json())==3
    assert client.post(url+'/check',json=cfg).json()==dict(rows=2)
    assert client.post(url+'/check',json=dict(cfg,method='star')).status_code==422
    assert client.post(url+'/check',json=dict(cfg,recipe={'terms':[dict(id='python_io',weight=1)]})).status_code==422
    export = client.post('/api/training/notebook/selection',json=cfg)
    assert export.status_code==200,export.text[:200]
    assert export.json()['metadata']['studio']['objective']=='best_of_n'
    uid=client.post(url+'/jobs',json=cfg).json()['id']
    assert uid in client.get(url+'/jobs').json()
    path = url+'/jobs/'+uid
    for _ in range(100):
        result = client.get(path).json()
        if result['status'] in ('completed','error'):
            break
        time.sleep(.1)
    assert result['status']=='completed',result
    assert result['covered']==result['accepted']==1
    assert json.loads(Path(result['dataset']).read_text())==dict(messages=[dict(role='user',content='a'),dict(role='assistant',content='1')])
    assert client.get(path+'?offset=1').json()['rows'][0]['prompt']=='b'
    assert client.get(path+'?round_id=2').status_code==404


def test_weight_plan_reads_sharded_headers_once(tmp_path):
    import torch
    from safetensors.torch import save_file
    from backend.services.weight_headers import elements
    index = tmp_path/'model.safetensors.index.json'
    index.write_text(json.dumps({'weight_map':{'a':'one.safetensors','b':'one.safetensors','c':'two.safetensors'}}))
    save_file({'a':torch.zeros(2,3),'b':torch.zeros(2)},tmp_path/'one.safetensors')
    save_file({'c':torch.zeros(3)},tmp_path/'two.safetensors')
    assert elements(tmp_path)==11
    index.write_text(json.dumps({'weight_map':{'a':'../one.safetensors'}}))
    with pytest.raises(ValueError,match='shard name'):
        elements(tmp_path)


def test_empty_selection_cannot_start_sft(tmp_path):
    data = tmp_path/'data'
    data.write_text('{"prompt":"q","reference":"4","candidates":["3"]}\n')
    result = run(settings(dataset=str(data)),tmp_path)
    assert result['dataset'] is None
    assert result['accepted']==result['covered']==0
