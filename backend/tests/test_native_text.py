import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
from backend.paths import atomic_json
from backend.services.llm_native_trainer import ENGINE,complete_checkpoint,load_records,NativeLLMTrainer


def test_text_references_do_not_enter_rollout_prompts(tmp_path):
    path=tmp_path/'data.jsonl'
    path.write_text(json.dumps({'messages':[{'role':'user','content':'question?'},
        {'role':'assistant','content':'SECRET reference'}]})+'\n'+json.dumps({'prompt':'zero?','answer':0})+'\n')
    rows=load_records(path)
    assert rows[0]['answer']=='SECRET reference' and 'SECRET' not in str(rows[0]['messages'])
    assert rows[1]['answer']=='0'


@pytest.mark.parametrize('row',[{'prompt':'x'},{'prompt':'x','answer':''},{'prompt':'x','answer':'y','image':'x.png'},
    {'messages':[{'role':'assistant','content':'target'}]}, {'messages':[{'role':'user','content':[{'type':'image'}]},
    {'role':'assistant','content':'target'}]}])
def test_bad_text_rows_fail_with_line_numbers(tmp_path,row):
    path=tmp_path/'data.jsonl';path.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='line 1'):load_records(path)


def checkpoint(path,step=2,engine=ENGINE):
    path.mkdir(parents=True)
    for name,value in {'native_state.pt':b'fixture','adapter_model.safetensors':b'fixture',
        'adapter_config.json':b'{}','tokenizer_config.json':b'{}'}.items():(path/name).write_bytes(value)
    files={p.name:p.stat().st_size for p in path.iterdir()}
    atomic_json(path/'native_manifest.json',{'engine':engine,'step':step,'files':files})
    return path


def test_checkpoint_requires_committed_correct_engine_and_complete_files(tmp_path):
    path=checkpoint(tmp_path/'checkpoint-2')
    assert complete_checkpoint(path)
    (path/'native_state.pt').write_bytes(b'truncated file')
    assert not complete_checkpoint(path)
    assert not complete_checkpoint(checkpoint(tmp_path/'vlm',engine='homellm_native_v1'))
    (path/'native_manifest.json').write_text('[]')
    assert not complete_checkpoint(path)


def test_native_resume_uses_latest_complete_checkpoint_and_extends_all_step_aliases(client,workspace,monkeypatch):
    from backend.routes import training
    from backend.services import processes
    monkeypatch.setattr(processes,'launch',lambda *a,**kw:SimpleNamespace(pid=999999999,poll=lambda:None))
    monkeypatch.setattr(training,'_raise_if_exited_early',lambda *a:None)
    data=workspace/'datasets/data.jsonl';data.write_text('{"prompt":"q","answer":"a"}\n')
    response=client.post('/api/training/start',json={'stage':'grpo','model_path':'local/model','dataset_path':str(data),
        'max_steps':2,'grpo_group_size':4,'grpo_prompt_batch_size':1,'grpo_train_batch_size':2})
    assert response.status_code==200,response.text
    identifier=response.json()['run_id'];config=json.loads((workspace/'.runs'/identifier/'config.json').read_text())
    assert config['llm_grpo_worker_version']==1
    output=Path(config['output_dir']);valid=checkpoint(output/'checkpoint-2')
    broken=checkpoint(output/'checkpoint-99',step=99);(broken/'native_state.pt').unlink()
    response=client.post('/api/training/runs/'+identifier+'/continue',json={'max_steps':4})
    assert response.status_code==200,response.text
    resumed=json.loads((workspace/'.runs'/response.json()['run_id']/'config.json').read_text())
    assert resumed['resume_from_checkpoint']==str(valid)
    assert resumed['max_steps']==resumed['grpo_max_steps']==resumed['grpo_max_optim_steps']==4
    assert resumed['output_dir']!=config['output_dir']


def test_legacy_rl_cannot_be_resumed_as_native(client,workspace):
    folder=workspace/'.runs/legacy';folder.mkdir()
    atomic_json(folder/'config.json',{'stage':'grpo','max_steps':2})
    response=client.post('/api/training/runs/legacy/continue',json={'max_steps':4})
    assert response.status_code==400 and 'Legacy/TRL' in response.text


def test_native_signature_checks_model_data_reward_but_allows_new_plan(tmp_path):
    data=tmp_path/'data.jsonl';data.write_text('{"prompt":"q","answer":"a"}\n')
    base=tmp_path/'base';base.mkdir();(base/'config.json').write_text('{}')
    trainer=NativeLLMTrainer.__new__(NativeLLMTrainer)
    trainer.config={'base_model_path':str(base),'data_path':str(data),'training_backend':'models-at-home',
        'max_steps':2,'grpo_reward_rules':[{'type':'exact_match'}]}
    trainer.model=SimpleNamespace(config=SimpleNamespace(_commit_hash=None));trainer.device='cpu'
    signature=trainer._signature()
    trainer.config['max_steps']=4;assert trainer._signature()==signature
    trainer.config['grpo_reward_rules']=[{'type':'format'}];assert trainer._signature()!=signature
    trainer.config['grpo_reward_rules']=[{'type':'exact_match'}]
    (base/'config.json').write_text('{"changed":true}');assert trainer._signature()!=signature
    (base/'config.json').write_text('{}')
    shard=base/'pytorch_model-00001-of-00002.bin';shard.write_bytes(b'old weights')
    binary_signature=trainer._signature();shard.write_bytes(b'new weights')
    assert trainer._signature()!=binary_signature


def test_unsloth_worker_dispatches_native_and_does_not_fallback(workspace,monkeypatch):
    from backend.services import grpo_worker,llm_native_trainer
    path=workspace/'.runs/native/config.json'
    atomic_json(path,{'llm_grpo_worker_version':1,'training_backend':'unsloth'})
    monkeypatch.setattr(sys,'argv',['worker','--config',str(path)])
    monkeypatch.setitem(sys.modules,'unsloth',SimpleNamespace())
    monkeypatch.setitem(sys.modules,'trl',None)
    def fail(*args):raise ValueError('native test failure')
    monkeypatch.setattr(llm_native_trainer,'NativeLLMTrainer',fail)
    monkeypatch.setattr(grpo_worker.runpy,'run_module',lambda *a,**kw:pytest.fail('Legacy trainer must never run'))
    with pytest.raises(ValueError,match='native test failure'):grpo_worker.main()
    assert json.loads((path.parent/'metrics.json').read_text())['status']=='error'


def test_uncommitted_checkpoint_is_never_resumed(tmp_path):
    assert not complete_checkpoint(checkpoint(tmp_path/'checkpoint-2.incomplete'))


def test_amp_overflow_retries_same_update_without_consuming_rollouts():
    from backend.services.vlm_native_trainer import NativeVLMTrainer
    trainer=NativeVLMTrainer.__new__(NativeVLMTrainer)
    pending=[object()];trainer.pending=pending
    trainer.scaler=SimpleNamespace(get_scale=lambda:32.)
    updates=[];trainer.metrics=SimpleNamespace(update=lambda **kw:updates.append(kw))
    results=iter([None,(1.,2.,3.,4.)]);trainer._update_once=lambda:next(results)
    assert trainer._update()==(1.,2.,3.,4.)
    assert trainer.pending is pending and trainer.amp_overflow_retries==1
    assert updates[0]['grad_scaler_scale']==32.


def test_amp_overflow_has_a_finite_retry_budget():
    from backend.services.vlm_native_trainer import NativeVLMTrainer
    trainer=NativeVLMTrainer.__new__(NativeVLMTrainer)
    trainer.scaler=SimpleNamespace(get_scale=lambda:1.)
    trainer.metrics=SimpleNamespace(update=lambda **kw:None)
    trainer._update_once=lambda:None
    with pytest.raises(ValueError,match='scaler retries'):trainer._update()
    assert trainer.amp_overflow_retries==17


def test_exhausted_prompt_budget_requires_explicit_extension(client,workspace,monkeypatch):
    from backend.routes import training
    from backend.services import processes
    monkeypatch.setattr(processes,'launch',lambda *a,**kw:SimpleNamespace(pid=999999999,poll=lambda:None))
    monkeypatch.setattr(training,'_raise_if_exited_early',lambda *a:None)
    data=workspace/'datasets/data.jsonl';data.write_text('{"prompt":"q","answer":"a"}\n')
    folder=workspace/'.runs/budget';folder.mkdir()
    output=workspace/'out/budget';path=checkpoint(output/'checkpoint-2')
    manifest=json.loads((path/'native_manifest.json').read_text());manifest.update(cursor=2,pending_completions=0)
    atomic_json(path/'native_manifest.json',manifest)
    config=training.TrainingRequest(stage='grpo',model_path='local/model',dataset_path=str(data),max_steps=2,grpo_max_prompts=2).model_dump()
    config['output_dir']=str(output);atomic_json(folder/'config.json',config)
    response=client.post('/api/training/runs/budget/continue',json={'max_steps':4})
    assert response.status_code==400 and 'budget' in response.text
    response=client.post('/api/training/runs/budget/continue',json={'max_steps':4,'max_prompts':6})
    assert response.status_code==200,response.text
    saved=json.loads((workspace/'.runs'/response.json()['run_id']/'config.json').read_text())
    assert saved['grpo_max_prompts']==6


@pytest.mark.parametrize('flags',[{'sdpo_ema_rate':.1},{'sdpo_full_logit_distillation':True},{'sdpo_distillation_topk':16}])
def test_unimplemented_text_sdpo_options_are_explicit_errors(client,workspace,monkeypatch,flags):
    from backend.services import processes
    monkeypatch.setattr(processes,'launch',lambda *a,**kw:pytest.fail('Must fail before a worker is launched'))
    data=workspace/'datasets/sdpo.jsonl';data.write_text('{"prompt":"q","answer":"a"}\n')
    response=client.post('/api/training/start',json={'stage':'grpo','grpo_algorithm':'sdpo','model_path':'local/model',
        'dataset_path':str(data),**flags})
    assert response.status_code==400 and 'selected-token' in response.text


def test_full_restore_accepts_real_tied_aliases_but_rejects_missing_weights(tmp_path):
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel
    from safetensors.torch import load_file
    from backend.services.native_checkpoints import load_full_state
    config=GPT2Config(vocab_size=16,n_positions=16,n_embd=16,n_layer=1,n_head=2,tie_word_embeddings=True)
    original=GPT2LMHeadModel(config);original.save_pretrained(tmp_path)
    weights=load_file(str(tmp_path/'model.safetensors'))
    assert 'lm_head.weight' not in weights
    restored=GPT2LMHeadModel(config);load_full_state(restored,weights)
    assert torch.equal(original.lm_head.weight,restored.lm_head.weight)
    assert restored.lm_head.weight is restored.transformer.wte.weight
    broken=dict(weights);broken.pop('transformer.h.0.mlp.c_fc.bias')
    with pytest.raises(ValueError,match='missing='):load_full_state(restored,broken)


def test_preserved_scheduler_horizon_does_not_restart_cosine():
    import torch
    trainer=NativeLLMTrainer.__new__(NativeLLMTrainer)
    trainer.config={'lr_schedule':'cosine','warmup_steps':0,'min_lr_ratio':0}
    trainer.optimizer=torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))],lr=.001)
    scheduler=trainer._make_scheduler(2)
    for _ in range(4):trainer.optimizer.step();scheduler.step()
    assert trainer.optimizer.param_groups[0]['lr']==0.
