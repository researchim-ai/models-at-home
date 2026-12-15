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
    monkeypatch.setattr(prefetch, 'find_spec', lambda name: None)
    for change in (dict(gpu_ids=[1]), dict(policy_turns=2), dict(grpo_algorithm='ngu'),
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
        outputs = [SamplingParams(text='',token_ids=prompt+[lora_request.version],finish_reason='stop')
                   for i in range(params.n)]
        return [SamplingParams(prompt=None, outputs=outputs)]
""")
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    monkeypatch.setenv('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    trainer = stub_trainer()
    seen = []
    trainer._collect = lambda prepared: seen.append((prepared[0], prepared[2][0].tolist()))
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
