"""Test the real pipe protocol with a deterministic substitute for the optional vLLM package."""
from pathlib import Path
from types import SimpleNamespace
from threading import Event

import pytest
import torch

from backend.services.trainers import prefetch
from backend.services.trainers.update import PolicyUpdate


def settings():
    return dict(policy_rollout_gpu=1, gpu_ids=[0], grpo_algorithm='grpo', stage='grpo',
                base_model_path='tiny', training_backend='models-at-home', tuning_method='lora',
                lora_r=8, mixed_precision='bf16', seq_len=64, grpo_max_prompts=3)


def test_rollout_checks(monkeypatch):
    monkeypatch.setattr(prefetch, 'rollout_engines', lambda: dict(linux=True, installed={'transformers':True}))
    prefetch.validate_rollout({**settings(), 'policy_turns': 4, 'policy_rollout_engine':'transformers'})
    for change in (dict(gpu_ids=[1]), dict(grpo_algorithm='ngu'),
                   dict(policy_token_budget=10), dict(training_backend='unsloth'), dict()):
        with pytest.raises(ValueError):
            prefetch.validate_rollout({**settings(), **change})


def stub_trainer():
    def save(path, **kwargs):
        Path(path, 'adapter_config.json').write_text('{}')
        Path(path, 'adapter_model.safetensors').touch()

    trainer = PolicyUpdate()
    trainer.config = settings()
    trainer.model = SimpleNamespace(dtype=torch.bfloat16, save_pretrained=save,
                                    config=SimpleNamespace(vocab_size=20),
                                    generation_config=SimpleNamespace(eos_token_id=2))
    trainer.metrics = SimpleNamespace(update=lambda **kwargs: None)
    trainer.rl = SimpleNamespace(dynamic_sampling=False, group_size=2, temperature=.8, max_new_tokens=8)
    trainer.data = [dict(messages=i) for i in [3, 4, 5]]
    trainer.order = [1, 0, 2]
    trainer.cursor, trainer.seed, trainer.step = 0, 42, 0
    trainer._encode = lambda x: dict(input_ids=torch.tensor([[x]]))
    return trainer


def test_pipe_and_snapshot_versions(tmp_path, monkeypatch):
    package = tmp_path / 'vllm'
    package.mkdir()
    (package / 'lora.py').write_text('class LoRARequest:\n    def __init__(self,name,version,path): self.version=version')
    (package / '__init__.py').write_text("""
import os
from types import SimpleNamespace as SamplingParams
class LLM:
    def __init__(self, **kwargs):
        assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'
        assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
        assert kwargs['trust_remote_code'] is False
    def generate(self,prompts,params,lora_request):
        prompt = prompts[0]['prompt_token_ids']
        assert params.logprobs == 1
        probs = [{token: SamplingParams(logprob=-0.5)} for token in prompt+[lora_request.version]]
        outputs = [SamplingParams(logprobs=probs, text='',token_ids=prompt+[lora_request.version],finish_reason='stop')
                   for i in range(params.n)]
        return [SamplingParams(prompt=None, outputs=outputs)]
""")
    monkeypatch.setenv('MAH_VLLM_LOGPROBS', '1')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    monkeypatch.setenv('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    trainer = stub_trainer()
    seen = []
    def collect(prepared):
        assert trainer._sampler_logps == [[-.5, -.5], [-.5, -.5]]
        seen.append((prepared[0], prepared[2][0].tolist()))
    trainer._collect = collect
    with prefetch.worker(trainer) as engine:
        prefetch.collect_groups(trainer, engine, 2)
        trainer.step += 1
        prefetch.collect_groups(trainer, engine, 2)
    assert engine._process is None
    assert seen == [(1, [4, 1]), (0, [3, 1]), (2, [5, 2])]


def test_overlap_and_reject_invalid_tokens():
    trainer = stub_trainer()
    generating, scored = Event(), Event()

    def generate(prompts, options):
        token = prompts[0]['prompt_token_ids'][0]
        if token == 3:
            generating.set()
            assert scored.wait(3)
            token = 20
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[token])] * 2)]

    def score(prepared):
        assert generating.wait(3)
        scored.set()

    trainer._collect = score
    engine = SimpleNamespace(generate=generate, set_lora_adapter=lambda **kwargs: None)
    with pytest.raises(ValueError, match='Invalid token'):
        prefetch.collect_groups(trainer, engine, 2)


def test_sglang_pipe_and_single_step_lag(tmp_path,monkeypatch):
    (tmp_path/'sglang.py').write_text("""
import os
class Engine:
    def __init__(self,**kw):
        assert not kw['trust_remote_code'] and kw['enable_lora']
        assert os.environ['CUDA_VISIBLE_DEVICES']=='1'
        self.adapter=None
    def load_lora_adapter(self,lora_name,lora_path):
        assert not self.adapter and os.path.exists(lora_path)
        self.adapter=lora_name
        return dict(success=True)
    def unload_lora_adapter(self,lora_name):
        assert lora_name==self.adapter
        self.adapter=None
        return dict(success=True)
    def generate(self,input_ids,sampling_params,return_logprob,lora_path):
        assert return_logprob and lora_path==self.adapter
        return [dict(output_ids=[5],meta_info=dict(output_token_logprobs=[(-.25,5,None)]))]*sampling_params['n']
    def shutdown(self): pass
""")
    monkeypatch.setenv('PYTHONPATH',str(tmp_path))
    trainer=stub_trainer()
    trainer.config.update(policy_rollout_engine='sglang',policy_rollout_mode='async',grpo_prompt_batch_size=1)
    trainer.pending=[]
    previous=[42]
    trainer.buffer=SimpleNamespace(items=previous)
    trainer.buffer.clear=lambda: trainer.buffer.items.clear()
    def collect(prepared):
        assert trainer._sampler_version==trainer.step-1
        assert trainer._sampler_logps==[[-.25],[-.25]]
        trainer.buffer.items.extend(prepared[2])
    trainer._collect=collect
    with prefetch.worker(trainer) as engine:
        for i in range(2):
            with prefetch.next_batch(trainer,engine,3):
                assert not trainer.pending and trainer.cursor==i+1
                trainer.step+=1
            assert len(trainer.pending)==2 and previous==[42]
            with pytest.raises(ValueError,match='two optimizer'):
                with prefetch.next_batch(trainer,engine,5): pass
            trainer.pending=[]
        with prefetch.next_batch(trainer,engine,3): pass
        assert trainer.cursor==2


def test_correction_gradient_and_fail_closed():
    from homellm.training.rl.loss import GRPOLoss
    trainer=stub_trainer()
    trainer._sampler_version=0
    trainer._sampler_logps=[[-3.,-.5]]
    item=SimpleNamespace(action_log_probs=torch.tensor([-1.,-.5]), action_mask=torch.ones(1,2),
                         log_probs_ref=None,advantages=torch.ones(1,1))
    prefetch.correct_rollouts(trainer,[item])
    assert item.rollout_weights.tolist()==[2.,1.]
    trainer.config.update(policy_rollout_mode='async')
    report = prefetch.correction_report(trainer,[item])
    assert report==dict(cap=2.,lag=0,clipped=.5,mean=1.5)
    trainer.step=2
    with pytest.raises(ValueError,match='stale'):
        prefetch.correction_report(trainer,[item])
    trainer.step=0
    current=item.action_log_probs.clone().unsqueeze(0).requires_grad_()
    loss,_=GRPOLoss()(current,item,compact_metrics=True)
    loss.backward()
    assert current.grad[0,0]==2*current.grad[0,1]<0
    for bad in [None,[None],[[-1.]],[[-1.,float('nan')]]]:
        trainer._sampler_logps=bad
        with pytest.raises(ValueError):
            prefetch.correct_rollouts(trainer,[item])
    trainer.step=2
    with pytest.raises(ValueError,match='stale'):
        prefetch.correct_rollouts(trainer,[item])


def test_autotune_budget():
    safe=PolicyUpdate._safe_width
    gib=2**30
    assert safe(8*gib,12*gib,0,100,4,4)==1
    assert safe(8*gib,12*gib,1024,100,1,4)==2
    assert safe(8*gib,12*gib,1024,100,4,2)==2
    assert safe(gib,12*gib,1024,100,4,4)==1
