"""Snapshot LoRA rollouts. Only the main thread touches trainer state."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.util import find_spec
from tempfile import TemporaryDirectory


def rollout_engines():
    """Probe availability without importing a CUDA runtime into the API process."""
    import json
    import subprocess

    from backend.services.text_environment import python_command

    engines = ('transformers', 'vllm', 'sglang')
    from sys import executable as api_python

    executable = python_command({})
    if executable == api_python:
        available = {name: find_spec(name) is not None for name in engines}
        # The lightweight SGLang client by itself cannot run a local sampling engine.
        available['sglang'] = available['sglang'] and find_spec('sgl_kernel') is not None
    else:
        probe = (
            'import sys,json,importlib.util;'
            'has=lambda k:importlib.util.find_spec(k) is not None;'
            'print(json.dumps({k:has(k) and (k!="sglang" or has("sgl_kernel")) for k in sys.argv[1:]}))'
        )
        try:
            result = subprocess.run(
                [executable, '-c', probe, *engines],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            available = json.loads(result.stdout.strip().splitlines()[-1])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            raise ValueError('Could not inspect the LLM interpreter for rollout packages') from exc
    return {'linux': sys.platform.startswith('linux'), 'installed': available}


def validate_rollout(config):
    gpu = config.get('policy_rollout_gpu')
    if gpu is None:
        return
    devices = config.get('gpu_ids', [])
    if len(devices) != 1 or gpu in devices:
        raise ValueError('Select one training GPU and a different rollout GPU')
    if (
        config['stage'] != 'grpo'
        or config['grpo_algorithm'] != 'grpo'
        or config['training_backend'] != 'models-at-home'
        or config['tuning_method'] != 'lora'
        or config.get('parallel_mode', 'single') != 'single'
        or config.get('fp16_pure')
        or config['lora_r'] > 64
        or config['mixed_precision'] not in ('fp16', 'bf16')
    ):
        raise ValueError(
            'External rollout requires native LLM GRPO, Transformers LoRA rank <=64 and AMP'
        )
    if config.get('policy_token_budget'):
        raise ValueError('Disable the global token cap for separate GPU rollouts')
    if config.get('policy_rollout_mode', 'sync') != 'sync':
        if config['grpo_temperature'] != 1.0:
            raise ValueError('Corrected sampling requires temperature = 1')
        if (
            config['grpo_group_size'] * config['grpo_prompt_batch_size']
            != config['grpo_train_batch_size'] * config['gradient_accumulation']
        ):
            raise ValueError('Corrected sampling requires one complete rollout batch per optimizer step')
    backend = config.get('policy_rollout_engine', 'vllm')
    status = rollout_engines()
    if not status['linux'] or not status['installed'].get(backend):
        raise ValueError(f'Rollout requires Linux and {backend} in the training Python environment')


@contextmanager
def worker(trainer):
    cfg = trainer.config
    if cfg.get('policy_rollout_gpu') is None:
        yield None
        return
    from homellm.training.rl.rollout_engine import VLLMSubprocessEngine

    if trainer.rl.dynamic_sampling:
        raise ValueError('Asynchronous rollout requires fixed sampling groups')
    engine = VLLMSubprocessEngine(
        cfg['base_model_path'],
        trainer.model.dtype,
        gpu_id=cfg['policy_rollout_gpu'],
        max_model_len=cfg['seq_len'],
        max_lora_rank=64,
    )
    engine.deterministic = cfg.get('policy_deterministic', False)
    engine.rollout_backend = cfg.get('policy_rollout_engine', 'vllm')
    try:
        engine.ensure_loaded()
        trainer.metrics.update(
            rollout_gpu=cfg['policy_rollout_gpu'], rollout_backend=engine.rollout_backend
        )
        yield engine
    finally:
        engine.shutdown()


def correct_rollouts(trainer, items):
    import torch

    samples = getattr(trainer, '_sampler_logps', None)
    lag = trainer.step - trainer._sampler_version
    if lag not in (0, 1) or not samples or len(samples) != len(items):
        raise ValueError('Missing sampler logprobs or stale policy version')
    cap = trainer.config.get('policy_rollout_cap', 2.0)
    for item, values in zip(items, samples, strict=True):
        old = item.action_log_probs.detach().float()
        sampled = old.new_tensor(values) if values is not None else old.new_empty(0)
        if sampled.shape != old.shape or not torch.isfinite(sampled).all() or (sampled > 1e-5).any():
            raise ValueError('Expected finite sampler log probabilities for every generated token')
        raw = (old - sampled).clamp(-40.0, 40.0).exp()
        mask = getattr(item, 'action_mask', None)
        if mask is not None:
            raw = raw.masked_fill(~mask.bool().reshape_as(raw), 1.0)
        item.rollout_weights = raw.clamp(max=cap)
        item.rollout_version = trainer._sampler_version
        item.rollout_clipped = int((raw > cap).sum())


def correction_report(trainer, items):
    """Report exactly the batch entering backward, including restored pending samples."""
    import torch

    allowed = 1 if trainer.config['policy_rollout_mode'] == 'async' else 0
    if any(
        item.rollout_version is None
        or not 0 <= trainer.step - item.rollout_version <= allowed
        or item.rollout_weights is None
        for item in items
    ):
        raise ValueError('Missing correction or stale rollout at optimizer boundary')
    weights = torch.cat(
        [
            item.rollout_weights[item.action_mask.bool().reshape_as(item.rollout_weights)]
            if getattr(item, 'action_mask', None) is not None
            else item.rollout_weights
            for item in items
        ]
    )
    return {
        'lag': max(trainer.step - item.rollout_version for item in items),
        'cap': trainer.config.get('policy_rollout_cap', 2.0),
        'clipped': sum(item.rollout_clipped for item in items) / weights.numel(),
        'mean': float(weights.mean()),
    }


def _options(trainer):
    eos = trainer.model.generation_config.eos_token_id
    params = {
        'n': trainer.rl.group_size,
        'temperature': trainer.rl.temperature,
        'top_p': 1.0,
        'top_k': -1,
        'max_tokens': trainer.rl.max_new_tokens,
        'stop_token_ids': [eos] if isinstance(eos, int) else eos,
    }

    if trainer.config.get('policy_rollout_mode', 'sync') != 'sync' or (
        os.getenv('MAH_VLLM_LOGPROBS') == '1'
        and os.getenv('MAH_POLICY_INSPECTOR') != '0'
        and (
            trainer.config.get('policy_rollout_engine') != 'transformers'
            or trainer.rl.temperature == 1.0
        )
    ):
        params['logprobs'] = 1
    return params


def _sample(engine, prompt, options, vocab_size):
    results = engine.generate([{'prompt_token_ids': prompt}], options)
    if len(results) != 1 or len(results[0].outputs) != options['n']:
        raise ValueError('Unexpected rollout group size')
    ids, logps = [], []
    for row in results[0].outputs:
        tokens = row.token_ids
        if not 0 < len(tokens) <= options['max_tokens'] or any(
            type(t) is not int or not 0 <= t < vocab_size for t in tokens
        ):
            raise ValueError('Invalid token sequence from sampler')
        values = getattr(row, 'sampled_logps', None)
        if values is not None and len(values) != len(tokens):
            raise ValueError('Sampler returned misaligned token probabilities')
        ids.append(tokens)
        logps.append(values)
    return ids, logps


def _generate_group(engine, prompt, options, vocab_size, tokenizer, example, turns, record=False):
    """No mutable trainer state is accessed in the generation thread."""
    ids, logps = _sample(engine, prompt, options, vocab_size)
    if turns == 1:
        return ids, logps, None
    import torch

    from .interaction import run_turns

    def respond(prefix, remaining, index, number):
        # Distinguish continuations of different answers, turns and prompts.
        seed = (options['seed'] + 1000003 * (1 + index * 32 + number)) % (2**31)
        follow = dict(options, n=1, max_tokens=remaining, seed=seed)
        tokens, values = _sample(engine, prompt + prefix.tolist(), follow, vocab_size)
        if logps[index] is None or values[0] is None:
            logps[index] = None
        else:
            # Observation positions get placeholders. The action mask excludes them from
            # correction statistics, gradients and sampler-gap reporting.
            logps[index] = logps[index] + [0.0] * (len(prefix) - len(logps[index])) + values[0]
        return torch.tensor(tokens[0], dtype=torch.long)

    actions = [torch.tensor(row, dtype=torch.long) for row in ids]
    interaction = run_turns(tokenizer, actions, example, turns, options['max_tokens'], respond, record=record)
    return [action.tolist() for action in actions], logps, interaction


@contextmanager
def _snapshot(trainer, engine):
    with TemporaryDirectory(prefix='mah-rollout-') as path, ThreadPoolExecutor(max_workers=1) as pool:
        trainer.model.save_pretrained(path, safe_serialization=True)
        version = trainer.step
        serial = getattr(trainer, '_snapshot_serial', 0) + 1
        trainer._snapshot_serial = serial
        engine.set_lora_adapter(
            lora_path=path, lora_name=f'policy-{version}-{serial}', lora_int_id=serial
        )
        params = _options(trainer)
        turns = trainer.config.get('policy_turns', 1)
        tokenizer = None
        if turns > 1:
            # Fast tokenizers mutate truncation/padding settings. Isolate the sampler copy.
            import copy

            if not hasattr(trainer, '_rollout_tokenizer'):
                trainer._rollout_tokenizer = copy.deepcopy(trainer.tokenizer)
            tokenizer = trainer._rollout_tokenizer

        def launch():
            index = trainer._next_index(trainer.order)
            from .interaction import initial_messages

            example = trainer.data[index]
            messages = initial_messages(example, turns) if turns > 1 else example['messages']
            inputs = trainer._encode(messages)
            prompt = inputs['input_ids'][0].tolist()
            options = dict(params, seed=(trainer.seed + trainer.cursor) % (2**31))
            future = pool.submit(
                _generate_group,
                engine,
                prompt,
                options,
                trainer.model.config.vocab_size,
                tokenizer,
                example,
                turns,
                trainer.config.get('policy_record_observations', False),
            )
            return index, inputs, future, version

        yield launch


def _consume(trainer, job):
    trainer.profile.phase('generate')
    index, inputs, future, version = job
    ids, logps, interaction = future.result()
    actions = [inputs['input_ids'].new_tensor(tokens) for tokens in ids]
    trainer._sampler_logps = logps
    trainer._sampler_version = version
    try:
        extra = {'interaction': interaction} if interaction is not None else {}
        trainer._collect(prepared=(index, inputs, actions), **extra)
    finally:
        trainer._sampler_logps = None
        del trainer._sampler_version
    trainer.profile.phase('prepare')


def collect_groups(trainer, engine, groups):
    count = min(groups, trainer.config['grpo_max_prompts'] - trainer.cursor)
    if count <= 0:
        return
    with _snapshot(trainer, engine) as launch:
        pending = launch()
        for i in range(count):
            job = pending
            if i + 1 < count:
                pending = launch()
            _consume(trainer, job)


@contextmanager
def next_batch(trainer, engine, target):
    """Overlap generation only. Rescore against the updated model before checkpointing."""
    if (
        engine is None
        or trainer.config.get('policy_rollout_mode') != 'async'
        or trainer.step + 1 >= target
        or (trainer.config.get('policy_round_steps') and
            (trainer.step + 1) % trainer.config['policy_round_steps'] == 0)
    ):
        yield
        return
    if trainer.pending:
        raise ValueError('Async rollout cannot carry samples across two optimizer steps')
    count = min(
        trainer.config['grpo_prompt_batch_size'], trainer.config['grpo_max_prompts'] - trainer.cursor
    )
    if count <= 0:
        yield
        return
    with _snapshot(trainer, engine) as launch:
        jobs = [launch() for _ in range(count)]
        yield
        # The just-finished step still uses the selected list for its reward statistics.
        trainer.buffer.items = []
        trainer.buffer.clear()
        for job in jobs:
            _consume(trainer, job)
        trainer.pending.extend(trainer.buffer.items)
