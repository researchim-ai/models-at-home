"""Regression coverage for real training failures found in the release audit."""
import json
from types import SimpleNamespace
import pytest
from backend.routes import training
from backend.services import processes


def test_grpo_presets_do_not_give_every_completion_the_same_reward():
    from homellm.training.rl.rewards.base import UniversalRuleReward
    for name, right, wrong, reference in [
        ('exact_match', 'red', 'blue', 'red'),
        ('math', '<answer>42</answer>', '<answer>7</answer>', '42'),
        ('format', '<think>work</think><answer>42</answer>', 'no tags', '42'),
    ]:
        reward = UniversalRuleReward.from_config([{'type': name}])
        assert reward(right, reference) > reward(wrong, reference), name
    reward = UniversalRuleReward.from_config([{'type': 'exact_match'}])
    assert reward('', '') == 0


def test_custom_reward_weights_keep_their_original_scale():
    from homellm.training.rl.rewards.base import UniversalRuleReward
    reward = UniversalRuleReward.from_config([{'weight': 3, 'conditions': [
        {'type': 'equals', 'value': '{{reference}}'}], 'reward_formula': '2.0'}])
    assert reward('red', 'red') == 6
    assert reward('blue', 'red') == 0
    with pytest.raises(ValueError):
        UniversalRuleReward.from_config([{'type': 'unknown'}])


@pytest.mark.parametrize('options', [
    {'grpo_reward_fn': 'custom'}, {'grpo_group_size': 1}, {'grpo_temperature': 0},
    {'grpo_clip_eps_low': -1}, {'grpo_kl_weight': -1}, {'grpo_train_batch_size': 0},
    {'grpo_prompt_batch_size':1,'grpo_group_size':8,'grpo_train_batch_size':32},
    {'grpo_algorithm': 'typo'}, {'grpo_max_steps': -1}, {'training_mode': 'epochs'},
    {'training_backend':'unsloth','parallel_mode':'multi_gpu','gpu_ids':[0,1]},
])
def test_invalid_grpo_fails_before_creating_run(client, workspace, monkeypatch, options):
    def forbidden(*args, **kwargs):
        pytest.fail('Invalid settings must not launch a worker')
    monkeypatch.setattr(processes, 'launch', forbidden)
    data = workspace / 'datasets/tiny.jsonl'
    data.write_text('{"prompt":"color?","answer":"red"}\n')
    response = client.post('/api/training/start', json={
        'stage': 'grpo', 'model_path': 'test/model', 'dataset_path': str(data), **options})
    assert response.status_code in (400, 422), response.text
    assert not list((workspace / '.runs').glob('*/config.json'))


def test_grpo_qlora_and_custom_rules_reach_worker(client, workspace, monkeypatch):
    monkeypatch.setattr(processes, 'launch', lambda *a, **kw: SimpleNamespace(pid=99999999,poll=lambda:None))
    monkeypatch.setattr(training, '_raise_if_exited_early', lambda *a: None)
    data = workspace / 'datasets/tiny.jsonl'
    data.write_text('{"prompt":"color?","answer":"red"}\n')
    rules = [{'conditions': [{'type': 'contains', 'value': '{{reference}}'}]}]
    response = client.post('/api/training/start', json={'stage':'grpo','model_path':'test/model',
        'dataset_path':str(data),'tuning_method':'qlora','grpo_reward_fn':'custom','grpo_reward_rules':rules})
    assert response.status_code == 200, response.text
    settings=json.loads((workspace/'.runs'/response.json()['run_id']/'config.json').read_text())
    assert settings['use_4bit'] and settings['use_lora']
    assert settings['grpo_reward_rules']==rules


def test_unsloth_sft_routes_options_to_modern_trl_without_removed_kwargs():
    from homellm.training.unsloth_sft import create_sft_trainer
    class Args:
        def __init__(self, *, learning_rate, max_length, dataset_text_field, packing):
            self.length=max_length
            assert learning_rate==.001 and dataset_text_field=='text' and not packing
    class Trainer:
        def __init__(self, *, model, processing_class, train_dataset, args):
            assert (model,processing_class,train_dataset)==('model','tokenizer','data')
            self.args=args
    trainer=create_sft_trainer(Trainer,Args,{'learning_rate':.001},'model','tokenizer','data',128)
    assert trainer.args.length==128


def test_unsloth_sft_preserves_legacy_api_support():
    from homellm.training.unsloth_sft import create_sft_trainer
    class Args:
        def __init__(self, *, learning_rate):assert learning_rate==.001
    class Trainer:
        def __init__(self, *, model, tokenizer, train_dataset, args, max_seq_length, dataset_text_field, packing):
            assert tokenizer=='tokenizer' and dataset_text_field=='text' and not packing
            self.length=max_seq_length
    assert create_sft_trainer(Trainer,Args,{'learning_rate':.001},'model','tokenizer','data',128).length==128


def test_unsloth_text_worker_shares_the_backend_runtime(monkeypatch):
    from backend.services.text_environment import python_command
    from backend.services import vlm_environment
    import sys
    monkeypatch.delenv('MAH_LLM_PYTHON',raising=False)
    monkeypatch.setattr(vlm_environment,'python_command',lambda:'/isolated/python')
    assert python_command({'training_backend':'unsloth'})==sys.executable
    assert python_command({'training_backend':'models-at-home'})==sys.executable
    monkeypatch.setenv('MAH_LLM_PYTHON','/missing/mah-python')
    with pytest.raises(ValueError,match='MAH_LLM_PYTHON'):
        python_command({})


def test_native_grpo_monitor_receives_real_metrics_and_keeps_last_values(tmp_path):
    from homellm.training.rl.trainer import GRPOTrainer
    trainer=GRPOTrainer.__new__(GRPOTrainer)
    trainer.config=SimpleNamespace(output_dir=str(tmp_path),ui_run_dir=str(tmp_path/'run'),
        use_wandb=False,batch_size=1,group_size=8,train_batch_size=2,epochs_per_step=1,learning_rate=.001)
    trainer.accelerator=None
    trainer.is_main_process=True
    trainer.global_step=2
    trainer.rollout_step=1
    trainer.planned_optim_total_steps=2
    trainer.planned_total_steps_uncapped=4
    trainer.scheduler=SimpleNamespace(get_last_lr=lambda:[.001])
    trainer._log_metrics({'loss':.25,'batch_reward_mean':.5,'grad_norm':1.2,'kl':.01})
    trainer._log_metrics({'status':'completed'})
    snapshot=json.loads((tmp_path/'run/metrics.json').read_text())
    assert snapshot['current_step']==snapshot['total_steps']==2
    assert snapshot['status']=='completed' and snapshot['reward']==.5 and snapshot['loss']==.25
    assert snapshot['steps_history']==[2] and snapshot['grad_norm_history']==[1.2]


def test_unsloth_grpo_batches_count_completions_instead_of_prompt_groups():
    from homellm.training.unsloth_grpo import grpo_batch_options
    config={'grpo_prompt_batch_size':1,'grpo_group_size':8,'grpo_train_batch_size':2}
    assert grpo_batch_options(config)=={'per_device_train_batch_size':2,'generation_batch_size':8}
    assert grpo_batch_options(config,2)['generation_batch_size']==16
    with pytest.raises(ValueError):grpo_batch_options({**config,'grpo_train_batch_size':3})


def test_lora_snapshot_preserves_live_policy_and_is_loadable(tmp_path):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    from peft import LoraConfig, get_peft_model
    from homellm.models.adapters import HFAdapter
    model=get_peft_model(GPT2LMHeadModel(GPT2Config(vocab_size=16,n_positions=16,n_embd=16,n_layer=1,n_head=2,
        attn_pdrop=0.,embd_pdrop=0.,resid_pdrop=0.)),LoraConfig(r=2,lora_alpha=4,target_modules=['c_attn'],task_type='CAUSAL_LM'))
    with torch.no_grad():
        for name,value in model.named_parameters():
            if 'lora_B' in name:value.fill_(.01)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    parameter_ids={id(v) for v in model.parameters() if v.requires_grad}
    ids=torch.tensor([[3,4,5,6]])
    model.eval()
    expected=model(ids).logits.detach()
    tokenizer=SimpleNamespace(save_pretrained=lambda path:None)
    accelerator=SimpleNamespace(is_main_process=True,state=SimpleNamespace(deepspeed_plugin=None,fsdp_plugin=None))
    HFAdapter().save_final(accelerator,model,tokenizer,tmp_path)
    assert parameter_ids=={id(v) for v in model.parameters() if v.requires_grad}
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())
    restored=GPT2LMHeadModel.from_pretrained(tmp_path).eval()
    assert torch.allclose(expected,restored(ids).logits,atol=1e-5)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model(ids,labels=ids).loss.backward()
    assert any('lora_B' in k and p.grad is not None and p.grad.abs().sum()>0 for k,p in model.named_parameters())


@pytest.mark.parametrize('schedule,floor,expected',[('linear',0,.0005),('constant',0,.001),('cosine',.2,.0006)])
def test_native_grpo_honors_optimizer_and_schedule(schedule,floor,expected):
    import torch
    from homellm.training.rl.trainer import GRPOTrainer
    from homellm.training.rl.legacy_config import GRPOConfig
    trainer=GRPOTrainer.__new__(GRPOTrainer)
    trainer.model=torch.nn.Linear(2,2)
    trainer.accelerator=None
    trainer.config=GRPOConfig(optimizer='adamw',learning_rate=.001,optimizer_betas=(.8,.9),
        optimizer_eps=1e-6,warmup_steps=0,min_lr_ratio=floor,lr_schedule=schedule)
    trainer.use_liger_fused_loss=False
    trainer.config.use_rollout_engine=False
    trainer._setup_optimizer(10)
    group=trainer.optimizer.param_groups[0]
    assert group['betas']==(.8,.9) and group['eps']==1e-6
    for _ in range(5):trainer.optimizer.step();trainer.scheduler.step()
    assert group['lr']==pytest.approx(expected)
