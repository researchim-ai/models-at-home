import json
from pathlib import Path
import time
import pytest
from PIL import Image
from backend.paths import atomic_json
from backend.services.environments.library import merge,browse,owned_dataset


def source(root,name,train,val=(),target='llm'):
    run=root/'.runs'/name;folder=root/'datasets/agent-data'/name
    run.mkdir(parents=True);folder.mkdir(parents=True)
    atomic_json(run/'config.json',{'stage':'environment_data','mode':'generate','generator':'arithmetic'})
    atomic_json(run/'metrics.json',{'status':'completed'})
    for split,rows in [('train',train),('validation',val)]:
        (folder/(split+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    result={'target':target,'train_path':str(folder/'train.jsonl'),'validation_path':str(folder/'validation.jsonl') if val else '', 'counts':{'train':len(train),'validation':len(val)},'revision':'fixture-sha','source':{'license':'test-license'},'invalid':0,'filtered':0,'diagnostics':[],'preview':[],'notes':'fixture'}
    atomic_json(folder/'result.json',result);atomic_json(folder/'manifest.json',result)
    return folder,result


def example(prompt,response,group):
    return {'prompt':prompt,'response':response,'messages':[{'role':'user','content':prompt},{'role':'assistant','content':response}],'source_group':group}


def options(root,*runs,**kwargs):
    return {'workspace_root':str(root),'source_runs':list(runs),'max_export_mb':16,'split_policy':'preserve','seed':42,'validation_fraction':.2,**kwargs}


def test_merge_deduplicates_and_moves_transitive_groups_to_validation(tmp_path):
    a,b='agentdata_a','agentdata_b'
    source(tmp_path,a,[example('common','answer','one'),example('other task turn','next','one'),example('independent','ok','two')])
    source(tmp_path,b,[example('common','alternative','three')],[example('common','answer','three')])
    result=merge(options(tmp_path,a,b),tmp_path/'out',tmp_path/'metrics.json')
    assert result['duplicates']==1 and result['counts']=={'train':1,'validation':3}
    train=[json.loads(line) for line in Path(result['train_path']).read_text().splitlines()]
    val=[json.loads(line) for line in Path(result['validation_path']).read_text().splitlines()]
    assert train[0]['prompt']=='independent'
    assert len({row['source_group'] for row in val})==1
    common=next(row for row in val if row['prompt']=='common' and row['response']=='answer')
    assert {origin['run_id'] for origin in common['dataset_lineage']}=={a,b}
    assert not (tmp_path/'out/merge-staging.sqlite3').exists()
    assert 'test-license' in (tmp_path/'out/manifest.json').read_text()


def test_merge_rejects_mixed_formats_and_keeps_source_files(tmp_path):
    folder,_=source(tmp_path,'agentdata_a',[example('a','b','a')]);before=(folder/'train.jsonl').read_bytes()
    source(tmp_path,'agentdata_b',[example('x','y','b')],target='preferences')
    with pytest.raises(ValueError,match='separately'):merge(options(tmp_path,'agentdata_a','agentdata_b'),tmp_path/'out',tmp_path/'metrics.json')
    assert (folder/'train.jsonl').read_bytes()==before


def test_merge_materializes_images_and_source_removal_does_not_break_image(tmp_path):
    image=tmp_path/'datasets/image.png';image.parent.mkdir();Image.new('RGB',(12,16),'red').save(image)
    for name,prompt in [('agentdata_a','color?'),('agentdata_b','shape?')]:source(tmp_path,name,[{**example(prompt,'red',name),'image':str(image)}],target='vlm')
    result=merge(options(tmp_path,'agentdata_a','agentdata_b'),tmp_path/'datasets/agent-data/merged',tmp_path/'metrics.json')
    rows=[json.loads(line) for line in Path(result['train_path']).read_text().splitlines()]
    image.unlink()
    assert len({row['image'] for row in rows})==1
    assert Image.open(rows[0]['image']).size==(12,16)


def test_browser_search_page_and_detail_do_not_truncate_stored_data(tmp_path):
    folder,result=source(tmp_path,'agentdata_a',[example(str(i),'needle' if i==3 else 'x'*5000,str(i)) for i in range(6)])
    page=browse(folder,result,limit=2)
    assert len(page['rows'])==2 and page['has_more'] and page['next_offset']==2 and page['rows'][0]['shortened']
    search=browse(folder,result,offset=2,search='needle')
    assert [row['index'] for row in search['rows']]==[3]
    assert len(json.loads((folder/'train.jsonl').read_text().splitlines()[0])['response'])==5000


def test_library_api_merge_worker_and_owned_paths(client,workspace):
    for name in ['agentdata_a','agentdata_b']:source(workspace,name,[example(name,'answer',name)])
    page=client.get('/api/environments/data/jobs/agentdata_a/records').json()
    assert page['rows'][0]['preview']['response']=='answer'
    assert client.get('/api/environments/data/jobs/agentdata_a/records/0').json()['record']['prompt']=='agentdata_a'
    assert client.get('/api/environments/data/jobs/agentdata_a/records?limit=1000').status_code==400
    assert client.get('/api/environments/data/jobs/agentdata_a/download').status_code==200
    response=client.post('/api/environments/data/merge',json={'source_runs':['agentdata_a','agentdata_b'],'name':'My mix'})
    assert response.status_code==200,response.text
    rid=response.json()['run_id'];deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        result=client.get('/api/environments/data/jobs/'+rid).json()
        if result['metrics']['status'] in ('completed','error') and not result['running']:break
        time.sleep(.1)
    assert result['metrics']['status']=='completed',result
    assert result['result']['counts']['train']==2
    assert client.post('/api/environments/data/merge',json={'source_runs':['agentdata_a','agentdata_a']}).status_code==422
    assert client.get('/api/environments/data/jobs/not-owned/records').status_code==400


def test_grouped_resplit_is_repeatable(tmp_path):
    for name in ['agentdata_a','agentdata_b']:source(tmp_path,name,[example(f'{name}-{i}','answer',f'group-{i}') for i in range(60)])
    c=options(tmp_path,'agentdata_a','agentdata_b',split_policy='resplit',validation_fraction=.3)
    first=merge(c,tmp_path/'out1',str(tmp_path/'m1.json'));second=merge(c,tmp_path/'out2',tmp_path/'m2.json')
    assert first['counts']==second['counts'] and first['counts']['validation']>0
    for split in ['train','validation']:assert (tmp_path/'out1'/f'{split}.jsonl').read_bytes()==(tmp_path/'out2'/f'{split}.jsonl').read_bytes()


def test_chained_merge_keeps_nested_manifest_history(tmp_path):
    for name in ['agentdata_a','agentdata_b']:source(tmp_path,name,[example(name,'answer',name)])
    folder=tmp_path/'datasets/agent-data/agentdata_first'
    result=merge(options(tmp_path,'agentdata_a','agentdata_b'),folder,tmp_path/'first.json')
    atomic_json(folder/'result.json',result)
    atomic_json(tmp_path/'.runs/agentdata_first/config.json',{'stage':'environment_data','mode':'merge'})
    atomic_json(tmp_path/'.runs/agentdata_first/metrics.json',{'status':'completed'})
    second=tmp_path/'datasets/agent-data/agentdata_second'
    merge(options(tmp_path,'agentdata_first','agentdata_a'),second,tmp_path/'second.json')
    nested=second/'sources/agentdata_first/sources/agentdata_b/manifest.json'
    assert nested.is_file() and json.loads(nested.read_text())['source']['license']=='test-license'
    assert json.loads((second/'manifest.json').read_text())['sources'][0]['manifest_snapshot']=='sources/agentdata_first/manifest.json'
