"""One group ahead, always within the same frozen policy version."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.util import find_spec
from tempfile import TemporaryDirectory
import sys


def validate_rollout(config):
    gpu = config.get('policy_rollout_gpu')
    if gpu is None:
        return
    devices = config.get('gpu_ids', [])
    if len(devices) != 1 or gpu in devices:
        raise ValueError('Select one training GPU and a different vLLM GPU')
    if (config['stage'] != 'grpo' or config['grpo_algorithm'] != 'grpo'
            or config['training_backend'] != 'models-at-home' or config['tuning_method'] != 'lora'
            or config.get('parallel_mode', 'single') != 'single' or config.get('fp16_pure')
            or config['lora_r'] > 64 or config['mixed_precision'] not in ('fp16', 'bf16')):
        raise ValueError('vLLM rollout requires native LLM GRPO, Transformers LoRA rank <=64 and AMP')
    if config.get('policy_turns', 1) != 1 or config.get('policy_token_budget'):
        raise ValueError('Disable LOOKUP and the global token cap for asynchronous vLLM')
    if not sys.platform.startswith('linux') or find_spec('vllm') is None:
        raise ValueError('vLLM rollout requires Linux and vllm in the training Python environment')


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
        cfg['base_model_path'], trainer.model.dtype, gpu_id=cfg['policy_rollout_gpu'],
        max_model_len=cfg['seq_len'], max_lora_rank=64,
    )
    try:
        engine.ensure_loaded()
        trainer.metrics.update(rollout_gpu=cfg['policy_rollout_gpu'], rollout_backend='vllm')
        yield engine
    finally:
        engine.shutdown()


def collect_groups(trainer, engine, groups):
    """Only token IDs cross the worker boundary. No optimizer step until all futures finish."""
    count = min(groups, trainer.config['grpo_max_prompts'] - trainer.cursor)
    if count <= 0:
        return
    eos = trainer.model.generation_config.eos_token_id
    params = dict(n=trainer.rl.group_size, temperature=trainer.rl.temperature,
                  top_p=1., top_k=-1, max_tokens=trainer.rl.max_new_tokens,
                  stop_token_ids=[eos] if isinstance(eos, int) else eos)

    def launch():
        index = trainer._next_index(trainer.order)
        inputs = trainer._encode(trainer.data[index]['messages'])
        prompt = dict(prompt_token_ids=inputs['input_ids'][0].tolist())
        options = dict(params, seed=(trainer.seed + trainer.cursor) % (2**31))
        return index, inputs, pool.submit(engine.generate, [prompt], options)

    with TemporaryDirectory(prefix='mah-rollout-') as path, ThreadPoolExecutor(max_workers=1) as pool:
        trainer.model.save_pretrained(path, safe_serialization=True)
        version = trainer.step + 1
        engine.set_lora_adapter(lora_path=path, lora_name=f'policy-{version}', lora_int_id=version)
        pending = launch()
        for i in range(count):
            trainer.profile.phase('generate')
            index, inputs, future = pending
            results = future.result()
            if len(results) != 1 or len(results[0].outputs) != params['n']:
                raise ValueError('Unexpected vLLM group size')
            actions = []
            for result in results[0].outputs:
                ids = result.token_ids
                if not 0 < len(ids) <= params['max_tokens'] or any(
                    type(t) is not int or not 0 <= t < trainer.model.config.vocab_size for t in ids
                ):
                    raise ValueError('Invalid token sequence from vLLM')
                actions.append(inputs['input_ids'].new_tensor(ids))
            if i + 1 < count:
                pending = launch()
            trainer._collect(prepared=(index, inputs, actions))
            trainer.profile.phase('prepare')
