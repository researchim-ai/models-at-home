"""Numerical, lifecycle and API boundary tests for the unified research workspace."""
import json
from pathlib import Path
import time
from types import SimpleNamespace
import zipfile
import pytest
from PIL import Image
from backend.paths import atomic_json
from backend.routes import lab,models,chat,vlm
from backend.services.lab import inventory,registry,evaluation,data_quality,interpretability,queue
from backend.services import processes


def dump(path,value):path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,value)
def jsonl(path,rows):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(json.dumps(r)+'\n' for r in rows));return path

def dataset(root,identifier,prefix,count=6,validation=None):
    folder=root/'datasets/agent-data'/identifier;folder.mkdir(parents=True)
    jsonl(folder/'train.jsonl',[{'prompt':f'{prefix}-{i}','response':str(i),'messages':[{'role':'user','content':f'{prefix}-{i}'},{'role':'assistant','content':str(i)}],'source_group':f'{prefix}-{i}'} for i in range(count)])
    jsonl(folder/'validation.jsonl',validation or [])
    result={'target':'llm','counts':{'train':count,'validation':len(validation or [])},'train_path':str(folder/'train.jsonl'),'validation_path':str(folder/'validation.jsonl') if validation else ''}
    dump(folder/'result.json',result);dump(folder/'manifest.json',result)
    dump(root/'.runs'/identifier/'config.json',{'stage':'environment_data','mode':'import'})
    dump(root/'.runs'/identifier/'metrics.json',{'status':'completed'})
    return folder,result


def model(root):
    folder=root/'models/toy';folder.mkdir(parents=True)
    (folder/'weights.bin').write_bytes(b'model weights')
    dump(folder/'config.json',{'model_type':'gpt2'})
    return folder


def test_inventory_preserves_histories_tags_and_redacts_credentials(client,workspace):
    dump(workspace/'.runs/run1/config.json',{'stage':'sft','experiment_name':'trial','api_key':'SECRET','learning_rate':.1})
    dump(workspace/'.runs/run1/metrics.json',{'status':'completed','steps_history':[1,2],'loss_history':[2.,1.],'val_steps_history':[2],'val_loss_history':[1.5]})
    response=client.get('/api/lab/inventory');assert response.status_code==200
    run=next(r for r in response.json()['experiments'] if r['id']=='run1')
    assert run['config']['api_key']=='[redacted]' and run['history'][1]['val_loss']==1.5
    assert client.put('/api/lab/experiments/run1/tags',json={'tags':['baseline']}).status_code==200
    report=client.get('/api/lab/experiments/run1/report');assert report.status_code==200 and 'SECRET' not in report.text and 'baseline' in report.text


def test_exact_match_and_f1_do_not_reward_substrings():
    assert evaluation.text_score('14','4')=={'exact_match':0.,'token_f1':0.}
    assert evaluation.text_score('  ПРИВЕТ мир ','привет мир')['exact_match']==1
    assert evaluation.text_score('red cat','blue cat')['token_f1']==.5


def test_paired_image_and_action_metrics_are_numeric_and_masked(tmp_path):
    Image.new('RGB',(4,4),'black').save(tmp_path/'a.png');Image.new('RGB',(4,4),'white').save(tmp_path/'b.png')
    assert evaluation.paired_image({'prediction_image':'a.png','reference_image':'b.png'},str(tmp_path/'test.jsonl'))['pixel_mse']==1
    perfect=evaluation.paired_image({'prediction_image':'a.png','reference_image':'a.png'},str(tmp_path/'test.jsonl'))
    assert perfect['psnr_db'] is None and perfect['identical']
    result=evaluation.paired_action({'prediction':[[1,3],[100,100]],'reference':[[0,1],[0,0]],'action_mask':[1,0]})
    assert result['action_mae']==1.5 and result['mae_per_horizon']==[1.5,None]
    with pytest.raises(ValueError):evaluation.paired_action({'prediction':[float('nan')],'reference':[0]})
    with pytest.raises(ValueError):evaluation.paired_action({'prediction':[1],'reference':[0],'action_mask':[0]})


def test_endpoint_ab_uses_same_prompt_and_seed_without_reference_leak(tmp_path,monkeypatch):
    from backend.services.environments import research_rollouts
    captured=[]
    def policy(c,messages,**kw):captured.append((c,messages,kw));return 'PRIVATE_REFERENCE' if c['policy_model']=='b' else 'wrong'
    monkeypatch.setattr(research_rollouts,'policy',policy)
    path=jsonl(tmp_path/'eval.jsonl',[{'prompt':'public question','reference':'PRIVATE_REFERENCE'}]);out=tmp_path/'out';out.mkdir()
    config=lab.EvaluationRequest(mode='endpoint',dataset_path=str(path),endpoint_a={'url':'http://localhost:8080/v1','model':'a'},endpoint_b={'url':'http://localhost:8081/v1','model':'b'}).model_dump()
    result=evaluation.evaluate(config,out,lambda _:None,lambda:False)
    assert result['metrics']['A:exact_match']==0 and result['metrics']['B:exact_match']==1
    assert result['paired_comparison']['exact_match']['delta_b_minus_a']==1
    assert all('PRIVATE_REFERENCE' not in str(messages) for c,messages,kw in captured)
    assert captured[0][2]['seed']==captured[1][2]['seed']


def test_perplexity_is_weighted_by_predicted_tokens(tmp_path):
    path=jsonl(tmp_path/'eval.jsonl',[{'text':'abc'},{'text':'abcdef'}]);out=tmp_path/'out';out.mkdir()
    c=lab.EvaluationRequest(mode='perplexity',dataset_path=str(path),model_path='demo',limit=2).model_dump()
    result=evaluation.evaluate(c,out,lambda _:None,lambda:False)
    assert result['metrics']['local:predicted_tokens']==7
    rows=[json.loads(line) for line in (out/'records.jsonl').read_text().splitlines()]
    expected=sum(r['scores']['local']['mean_nll']*r['scores']['local']['predicted_tokens'] for r in rows)/7
    assert result['metrics']['local:mean_nll']==pytest.approx(expected)


def test_actual_activation_patch_ablation_and_gradients_have_controls(tmp_path):
    c=lab.InterpretRequest(module='blocks.0',position=5).model_dump()
    result=interpretability.analyze(c,tmp_path,lambda _:None,lambda:False)
    assert set(result['outcomes'])=={'clean','corrupt','patched','ablated'}
    assert len(result['tokens'])==len(c['clean_prompt'].encode())
    assert any(t['gradient_rms']>0 for t in result['tokens'])
    assert result['outcomes']['patched']['target_probability']!=result['outcomes']['ablated']['target_probability']
    with pytest.raises(ValueError,match='same token count'):
        interpretability.analyze({**c,'corrupt_prompt':'x'},tmp_path,lambda _:None,lambda:False)
    with pytest.raises(ValueError,match='fewer times'):
        interpretability.analyze({**c,'call_index':1},tmp_path,lambda _:None,lambda:False)


def test_data_audit_detects_input_image_and_group_leakage(tmp_path):
    Image.new('RGB',(4,4),'red').save(tmp_path/'a.png')
    row={'prompt':'question','response':'answer','image':'a.png','source_group':'task-1'}
    train=jsonl(tmp_path/'train.jsonl',[row,row]);validation=jsonl(tmp_path/'validation.jsonl',[{**row,'response':'another answer'}])
    result=data_quality.audit({'train_path':str(train),'validation_path':str(validation),'max_records':10,'max_export_mb':16},tmp_path,lambda _:None,lambda:False)
    assert result['duplicates']['train']==1 and result['leakage']['same_input']==1 and result['leakage']['same_image_pixels']==1 and result['leakage']['source_groups']==1
    assert not result['partial'] and result['counts']['valid']==3


def test_dataset_version_is_immutable_and_changes_only_the_selected_target(tmp_path):
    folder,source=dataset(tmp_path,'agentdata_source','a');before=(folder/'train.jsonl').read_bytes();out=tmp_path/'version';out.mkdir()
    c={'workspace_root':str(tmp_path),'source_run':'agentdata_source','edits':[{'split':'train','index':0,'record':{'prompt':'new question','response':'new answer'}}],'max_export_mb':16}
    result=data_quality.version(c,out,lambda _:None,lambda:False)
    assert (folder/'train.jsonl').read_bytes()==before and result['counts']['train']==6
    first=json.loads((out/'train.jsonl').read_text().splitlines()[0]);assert first['response']=='new answer' and first['source_group']=='a-0'
    assert first['dataset_lineage'][0]['edited']


def test_weighted_mix_samples_without_replacement_and_keeps_validation(tmp_path):
    from backend.services.environments.library import merge
    dataset(tmp_path,'agentdata_a','a');dataset(tmp_path,'agentdata_b','b')
    c={'workspace_root':str(tmp_path),'source_runs':['agentdata_a','agentdata_b'],'source_weights':{'agentdata_a':3,'agentdata_b':1},'train_samples':8,'split_policy':'preserve','seed':42,'validation_fraction':0,'max_export_mb':16}
    out=tmp_path/'mix'
    result=merge(c,out,tmp_path/'metrics.json')
    assert result['counts']['train']==8
    assert result['sampling']['agentdata_a']['selected']==6 and result['sampling']['agentdata_b']['selected']==2
    contents=(out/'train.jsonl').read_text();out2=tmp_path/'mix2';other=merge(c,out2,tmp_path/'metrics2.json')
    assert [json.loads(line)['prompt'] for line in contents.splitlines()]==[json.loads(line)['prompt'] for line in (out2/'train.jsonl').read_text().splitlines()]


def test_model_trash_restore_protects_active_models_and_exports_integrity(client,workspace):
    path=model(workspace);identifier=inventory.models(workspace)[0]['id']
    chat._loaded_model_path=str(path)
    try:assert client.post(f'/api/lab/models/{identifier}/trash').status_code==400
    finally:chat._loaded_model_path=None
    out=workspace/'archive';out.mkdir()
    exported=registry.export({'workspace_root':str(workspace),'model_id':identifier},out,lambda _:None,lambda:False)
    with zipfile.ZipFile(exported['archive_path']) as archive:assert archive.read('weights.bin')==b'model weights' and 'studio-export-manifest.json' in archive.namelist()
    moved=client.post(f'/api/lab/models/{identifier}/trash');assert moved.status_code==200 and not path.exists()
    trash_id=moved.json()['id'];assert client.post(f'/api/lab/models/trash/{trash_id}/restore').status_code==200 and path.is_dir()
    moved=registry.trash(workspace,identifier);assert client.post('/api/lab/models/trash/'+moved['id']+'/purge',json={'confirmation':'wrong'}).status_code==400
    assert client.post('/api/lab/models/trash/'+moved['id']+'/purge',json={'confirmation':moved['id']}).status_code==200


def test_queue_priority_cpu_environment_and_completed_transition(tmp_path,monkeypatch):
    a=queue.enqueue(tmp_path,'interpretability',{'model_path':'demo'},'first',1,1,'cpu');b=queue.enqueue(tmp_path,'interpretability',{'model_path':'demo'},'second',2,1,'cpu')
    value=queue.state(tmp_path);value['enabled']=True;queue.write(tmp_path,value)
    seen=[]
    def start(req):
        seen.append((req.model_path,processes._worker_overrides.get()))
        dump(tmp_path/'.runs/queued_run/config.json',{'stage':'lab_interpretability'});dump(tmp_path/'.runs/queued_run/metrics.json',{'status':'completed'})
        return {'run_id':'queued_run'}
    monkeypatch.setattr(queue,'adapter',lambda _: (lab.InterpretRequest,start))
    monkeypatch.setattr(queue,'resources',lambda:{'free_ram_gib':10,'gpus':[]})
    queue.tick(tmp_path);rows=queue.state(tmp_path)['entries'];assert next(r for r in rows if r['id']==b['id'])['status']=='running'
    assert seen[0][1]['CUDA_VISIBLE_DEVICES']=='' and processes._worker_overrides.get() is None
    value=queue.state(tmp_path);value['enabled']=False;queue.write(tmp_path,value);queue.tick(tmp_path)
    assert next(r for r in queue.state(tmp_path)['entries'] if r['id']==b['id'])['status']=='completed'


def test_queue_waits_for_memory_and_never_accepts_arbitrary_commands(tmp_path,monkeypatch):
    row=queue.enqueue(tmp_path,'interpretability',{'model_path':'demo'},'one',0,8,'cpu');value=queue.state(tmp_path);value['enabled']=True;queue.write(tmp_path,value)
    monkeypatch.setattr(queue,'resources',lambda:{'free_ram_gib':1,'gpus':[]});queue.tick(tmp_path)
    assert queue.state(tmp_path)['entries'][0]['status']=='queued' and 'RAM' in queue.state(tmp_path)['entries'][0]['reason']
    with pytest.raises(ValueError):queue.enqueue(tmp_path,'interpretability',{'command':'rm -rf /'},'bad',0,1,'cpu')
    value=queue.state(tmp_path);value['entries'][0]['status']='dispatching';queue.write(tmp_path,value);queue.recover(tmp_path)
    assert queue.state(tmp_path)['entries'][0]['status']=='interrupted'


def test_native_api_worker_completes_saved_prediction_evaluation(client,workspace):
    path=jsonl(workspace/'eval.jsonl',[{'prompt':'2+2','prediction':'4','reference':'4'}])
    response=client.post('/api/lab/evaluation',json={'dataset_path':str(path)});assert response.status_code==200,response.text
    identifier=response.json()['run_id'];deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        job=client.get('/api/lab/jobs/'+identifier).json()
        if not job['running'] and job['metrics']['status'] in ('completed','error'):break
        time.sleep(.05)
    assert job['metrics']['status']=='completed',job
    assert job['result']['metrics']['prediction:exact_match']==1
    assert client.get('/api/lab/jobs/'+identifier+'/download?artifact=records').status_code==200
    assert client.get('/api/lab/jobs/missing/download').status_code==400


def test_local_hf_checkpoint_supports_nll_and_real_hooks(tmp_path):
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    torch.set_num_threads(2);torch.manual_seed(42)
    path=tmp_path/'hf';path.mkdir()
    tokenizer=Tokenizer(WordLevel({'[UNK]':0,'red':1,'blue':2,'cat':3,'dog':4},unk_token='[UNK]'));tokenizer.pre_tokenizer=Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]').save_pretrained(path)
    GPT2LMHeadModel(GPT2Config(vocab_size=5,n_embd=16,n_layer=1,n_head=2,n_positions=32)).save_pretrained(path)
    file=jsonl(tmp_path/'test.jsonl',[{'text':'red cat dog'}]);out=tmp_path/'eval';out.mkdir()
    c=lab.EvaluationRequest(mode='perplexity',model_path=str(path),dataset_path=str(file),context_tokens=16).model_dump()
    result=evaluation.evaluate(c,out,lambda _:None,lambda:False);assert result['metrics']['local:predicted_tokens']==2
    c=lab.InterpretRequest(model_path=str(path),module='transformer.h.0',clean_prompt='red cat',corrupt_prompt='blue cat',position=0).model_dump()
    result=interpretability.analyze(c,tmp_path,lambda _:None,lambda:False)
    assert result['teaching_model'] is False and any(t['gradient_rms']>0 for t in result['tokens'])


def test_queue_can_cancel_a_slow_dispatch_without_holding_file_lock(tmp_path,monkeypatch):
    import threading
    row=queue.enqueue(tmp_path,'interpretability',{'model_path':'demo'},'slow',0,1,'cpu');value=queue.state(tmp_path);value['enabled']=True;queue.write(tmp_path,value)
    started=threading.Event();release=threading.Event()
    def start(req):
        started.set();release.wait(timeout=5)
        dump(tmp_path/'.runs/late/config.json',{'stage':'lab_interpretability'});return {'run_id':'late'}
    monkeypatch.setattr(queue,'adapter',lambda _:(lab.InterpretRequest,start));monkeypatch.setattr(queue,'resources',lambda:{'free_ram_gib':10,'gpus':[]})
    thread=threading.Thread(target=queue.tick,args=(tmp_path,));thread.start()
    assert started.wait(timeout=2)
    cancelled=queue.change(tmp_path,row['id'],'cancel');assert cancelled['cancel_requested']
    release.set();thread.join(timeout=5);assert not thread.is_alive()
    assert queue.state(tmp_path)['entries'][0]['status']=='stopped'


def test_corrupt_queue_is_preserved_instead_of_silently_discarded(tmp_path):
    file=queue.folder(tmp_path)/'queue.json';file.write_text('{bad json')
    with pytest.raises(ValueError):queue.state(tmp_path)
    assert file.read_text()=='{bad json'


def test_image_references_cannot_read_outside_selected_evaluation_directory(tmp_path):
    Image.new('RGB',(4,4),'red').save(tmp_path/'private.png');folder=tmp_path/'evaluation';folder.mkdir()
    with pytest.raises(ValueError,match='inside the JSONL directory'):
        evaluation.image_path(str(folder/'data.jsonl'),'../private.png')


def test_builder_looped_checkpoint_can_patch_a_specific_shared_invocation(tmp_path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from backend.services.blueprint_model import StudioBlueprintConfig,StudioBlueprintForCausalLM
    from backend.services.blueprints import validate
    torch.set_num_threads(2);torch.manual_seed(42)
    tokenizer=Tokenizer(WordLevel({'[UNK]':0,'red':1,'blue':2,'cat':3},unk_token='[UNK]'));tokenizer.pre_tokenizer=Whitespace()
    path=tmp_path/'looped';path.mkdir();PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]').save_pretrained(path)
    spec=validate({'hidden_size':16,'vocab_size':4,'max_position_embeddings':16,'blocks':[{'id':'embed','type':'token_embedding'},{'id':'core','type':'loop','params':{'iterations':3,'body':[{'type':'llama_block','params':{'num_heads':4,'num_kv_heads':2,'intermediate_size':32,'use_liger':False}}]}},{'id':'norm','type':'rmsnorm','params':{'use_liger':False}}]})
    config=StudioBlueprintConfig(vocab_size=4,hidden_size=16,max_position_embeddings=16,blueprint=spec,tie_word_embeddings=False,use_cache=False,studio_graph_version=1)
    StudioBlueprintForCausalLM(config).save_pretrained(path)
    c=lab.InterpretRequest(model_path=str(path),module='model.modules_dict.core.body.layers.0',call_index=1,position=0,clean_prompt='red cat',corrupt_prompt='blue cat').model_dump()
    result=interpretability.analyze(c,tmp_path,lambda _:None,lambda:False)
    assert result['call_index']==1 and len(result['tokens'])==2 and any(t['gradient_rms']>0 for t in result['tokens'])


def test_worker_imports_torch_without_shadowing_stdlib_queue(client,workspace):
    path=jsonl(workspace/'worker-text.jsonl',[{'text':'abc'}])
    response=client.post('/api/lab/evaluation',json={'mode':'perplexity','model_path':'demo','dataset_path':str(path),'limit':1})
    assert response.status_code==200
    identifier=response.json()['run_id'];deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        job=client.get('/api/lab/jobs/'+identifier).json()
        if not job['running'] and job['metrics']['status'] in ('completed','error'):break
        time.sleep(.05)
    assert job['metrics']['status']=='completed',job
    assert job['result']['metrics']['local:predicted_tokens']==2


def test_queue_corruption_does_not_prevent_other_services(tmp_path):
    folder=tmp_path/'.lab';folder.mkdir();path=folder/'queue.json';path.write_text('{broken')
    queue.start_scheduler(tmp_path)
    assert path.read_text()=='{broken'
    with pytest.raises(ValueError):queue.state(tmp_path)


def test_queue_data_and_world_adapters_and_mix_template(client,workspace):
    from backend.routes import world_models
    assert queue.adapter('world')==(world_models.WorldRequest,world_models.start)
    assert queue.adapter('data_mix')==(lab.MixRequest,lab.start_mix)
    assert queue.adapter('data_version')==(lab.VersionRequest,lab.start_version)
    dump(workspace/'.runs/agentdata_mix/config.json',{'stage':'environment_data','task':'data_mix','source_runs':['agentdata_a','agentdata_b'],'source_weights':{'agentdata_a':3,'agentdata_b':1},'name':'Mix','train_samples':8,'seed':42})
    dump(workspace/'.runs/agentdata_mix/metrics.json',{'status':'completed'})
    response=client.get('/api/lab/queue/template/agentdata_mix')
    assert response.status_code==200,response.text
    assert response.json()['kind']=='data_mix'
    assert response.json()['payload']['source_weights']=={'agentdata_a':3,'agentdata_b':1}


def test_audit_records_malformed_message_without_crashing(tmp_path):
    path=jsonl(tmp_path/'bad.jsonl',[{'messages':[123]},{'text':'fine'}])
    result=data_quality.audit({'train_path':str(path),'max_records':10,'max_export_mb':16},tmp_path,lambda _:None,lambda:False)
    assert result['counts']['invalid']==1 and result['counts']['valid']==1
    assert result['issues'][0]['index']==0
