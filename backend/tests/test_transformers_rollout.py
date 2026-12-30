"""Offline cross-checks for the separate Transformers sampler and tool masks."""

from types import SimpleNamespace

import pytest
import torch
from homellm.training.rl.transformers_worker import generate, replace_adapter

from backend.services.trainers import prefetch
from backend.services.trainers.interaction import feedback_tokens


def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=15,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            bos_token_id=None,
            eos_token_id=None,
        )
    ).eval()


def test_logprobs_match_teacher_forcing():
    model = tiny_model()
    prefix = [1, 4, 3]
    options = {'n': 3, 'temperature': 1.0, 'max_tokens': 5, 'logprobs': 1, 'stop_token_ids': [2, 5]}
    rows = generate(model, {'prompt_token_ids': prefix}, options)['outputs']
    assert len(rows) == 3
    for row in rows:
        tokens = row['token_ids']
        assert len(tokens) == 5 or tokens[-1] in (2, 5)
        assert not set(tokens[:-1]).intersection({2, 5})
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([prefix + tokens]), use_cache=False).logits[
                0, len(prefix) - 1 : -1
            ]
            expected = logits.log_softmax(-1).gather(-1, torch.tensor(tokens)[:, None])[:, 0]
        torch.testing.assert_close(torch.tensor(row['sampled_logps']), expected, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match='untempered'):
        generate(model, {'prompt_token_ids': prefix}, dict(options, temperature=0.5))


def test_refresh_reuses_base(tmp_path):
    from peft import LoraConfig, get_peft_model

    source = get_peft_model(
        tiny_model(), LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj'], task_type='CAUSAL_LM')
    )
    source.save_pretrained(tmp_path)
    replica = replace_adapter(tiny_model(), str(tmp_path))
    key = next(k for k in dict(source.named_parameters()) if 'lora_B' in k)
    with torch.no_grad():
        source.get_parameter(key).fill_(0.25)
    source.save_pretrained(tmp_path)
    assert not torch.equal(replica.get_parameter(key), source.get_parameter(key))
    assert replace_adapter(replica, str(tmp_path)) is replica
    torch.testing.assert_close(replica.get_parameter(key), source.get_parameter(key))


def test_observation_excluded_from_sampler_correction():
    def sample(prompts, options):
        initial = prompts[0]['prompt_token_ids'] == [4]
        if not initial:
            assert prompts == [{'prompt_token_ids': [4, 1, 6, 7]}]
            assert options['max_tokens'] == 5
        row = SimpleNamespace(token_ids=[1 if initial else 2], sampled_logps=[-0.5])
        return [SimpleNamespace(outputs=[row])]

    tokenizer = SimpleNamespace(
        decode=lambda ids, **kw: 'CALC 2 * 4' if ids[0] == 1 else '8', encode=lambda text, **kw: [6, 7]
    )
    ids, logps, (texts, masks, lengths, traces) = prefetch._generate_group(
        SimpleNamespace(generate=sample),
        [4],
        {'n': 1, 'seed': 5, 'max_tokens': 8},
        10,
        tokenizer,
        {'metadata': {'policy_tools': ['CALC']}},
        2,
    )
    assert ids == [[1, 6, 7, 2]] and logps == [[-0.5, 0.0, 0.0, -0.5]]
    assert texts == ['8'] and lengths == [2] and traces[0][0]['found']
    assert masks[0].tolist() == [1, 0, 0, 1]
    trainer = SimpleNamespace(
        _sampler_logps=logps, _sampler_version=0, step=1, config={'policy_rollout_mode': 'async'}
    )
    item = SimpleNamespace(
        action_log_probs=torch.tensor([-0.5, -20.0, -50.0, -0.5]), action_mask=masks[0]
    )
    prefetch.correct_rollouts(trainer, [item])
    report = prefetch.correction_report(trainer, [item])
    assert report['mean'] == 1.0 and report['clipped'] == 0.0 and report['lag'] == 1


def test_feedback_preserves_only_one_sampled_end_of_turn():
    def template(messages, **kwargs):
        assert messages[-1]['content'] == 'Observation: 8'
        return messages[1]['content'] + '<end>8'

    tokenizer = SimpleNamespace(
        chat_template=True,
        all_special_ids=[9],
        apply_chat_template=template,
        encode=lambda text, **kwargs: [9, 8],
    )
    assert feedback_tokens(tokenizer, '8', 9, True) == [8]
    assert feedback_tokens(tokenizer, '8', 3, True) == [9, 8]


def test_engine_catalog_uses_training_interpreter(client, monkeypatch):
    from backend.services import text_environment

    monkeypatch.setattr(text_environment, 'python_command', lambda config: '/test/llm-python')

    def probe(args, **kwargs):
        assert args[0] == '/test/llm-python' and args[1] == '-c'
        assert kwargs['timeout'] <= 10
        return SimpleNamespace(stdout='{"transformers": true, "vllm": false, "sglang": false}\n')

    monkeypatch.setattr('subprocess.run', probe)
    response = client.get('/api/training/rollout-engines')
    assert response.status_code == 200
    assert response.json()['installed'] == {'transformers': True, 'vllm': False, 'sglang': False}


def test_deterministic_rejects_external_sampler_before_launch(client):
    response = client.post(
        '/api/training/start',
        json={
            'stage': 'grpo',
            'training_backend': 'models-at-home',
            'policy_deterministic': True,
            'policy_rollout_gpu': 1,
            'policy_rollout_engine': 'vllm',
            'gpu_ids': [0],
        },
    )
    assert response.status_code == 400 and 'Deterministic' in response.text
