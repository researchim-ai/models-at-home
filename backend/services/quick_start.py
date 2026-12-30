"""Small, reversible single-GPU training plans. No weight allocation during inspection."""

import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

from .world_resources import GIB, hardware


class Problem(ValueError):
    def __init__(self, code, line=None):
        self.code, self.line = code, line
        super().__init__(code)


def example(root, recipe):
    target = root / 'datasets'
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        dir=target,
        prefix='quick-' + recipe + '-',
        suffix='.jsonl',
        delete=False,
    ) as out:
        for i in range(64):
            a, b = 11 + i, 3 + i % 9
            prompt = f'Add {a} and {b}. Reply with only the number.'
            answer = str(a + b)
            if recipe == 'chat':
                row = {
                    'messages': [
                        {'role': 'user', 'content': prompt},
                        {'role': 'assistant', 'content': answer},
                    ]
                }
            elif recipe == 'instruct':
                row = {'instruction': prompt, 'output': answer}
            else:
                from .pipelines.workflow_data import arithmetic
                row = arithmetic(i)
            print(json.dumps(row), file=out)
    return out.name


def sample(path, recipe):
    if path.suffix.lower() != '.jsonl' or not path.is_file():
        raise Problem('dataset')
    count, longest = 0, 0
    with path.open('rb') as stream:
        for line in range(1, 257):
            raw = stream.readline(1024 * 1024 + 1)
            if not raw:
                break
            if len(raw) > 1024 * 1024:
                raise Problem('large_row', line)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except (ValueError, RecursionError) as exc:
                raise Problem('json', line) from exc
            if not isinstance(row, dict) or any(
                row.get(k) for k in ('images', 'image', 'policy_tools', 'environment', 'image_refs')
            ):
                raise Problem('text_only', line)
            if recipe == 'chat':
                messages = row.get('messages')
                if (
                    not isinstance(messages, list)
                    or len(messages) < 2
                    or any(
                        not isinstance(m, dict) or m.get('role') not in ('user', 'assistant', 'system')
                        for m in messages
                    )
                    or messages[-1]['role'] != 'assistant'
                    or messages[-2]['role'] != 'user'
                ):
                    raise Problem('chat', line)
                fields = [m.get('content') for m in messages]
                prompt, answer = fields[-2:]
            else:
                keys = ('prompt', 'answer') if recipe == 'grpo' else ('instruction', 'output')
                prompt, answer = (row.get(k) for k in keys)
                if recipe == 'grpo':
                    if 'messages' in row:
                        raise Problem('grpo', line)
                    if type(answer) is int or (type(answer) is float and math.isfinite(answer)):
                        answer = str(answer)
                fields = [prompt, answer]
                if recipe == 'instruct' and row.get('input'):
                    fields.append(row['input'])
            if not all(isinstance(s, str) and s.strip() for s in fields):
                raise Problem(recipe, line)
            longest = max(longest, sum(map(len, fields)))
            if not count:
                preview = {'prompt': prompt[:240], 'answer': answer[:160]}
            count += 1
            if count == 32:
                break
    if not count:
        raise Problem('empty')
    return {'count': count, 'longest': longest, **preview}


def signature(path):
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def inspect_model(folder, *, vision=False):
    from safetensors import SafetensorError, safe_open

    meta = folder / 'config.json'
    if not meta.is_file() or meta.stat().st_size > 4 * 1024**2:
        raise Problem('model')
    try:
        cfg = json.loads(meta.read_text(encoding='utf-8'))
    except ValueError as exc:
        raise Problem('model') from exc
    if (
        not isinstance(cfg, dict)
        or bool(cfg.get('vision_config')) != vision
        or cfg.get('quantization_config')
        or cfg.get('is_encoder_decoder')
    ):
        raise Problem('architecture')
    tokenizers = [
        p
        for p in (folder / 'tokenizer.json', folder / 'tokenizer.model', folder / 'vocab.json')
        if p.is_file()
    ]
    if not tokenizers:
        raise Problem('tokenizer')
    weights = sorted(folder.glob('model*.safetensors'))
    if not weights:
        raise Problem('weights')
    files = [meta, *weights, *tokenizers]
    for name in ('tokenizer_config.json', 'chat_template.jinja', 'model.safetensors.index.json'):
        if (folder / name).is_file():
            files.append(folder / name)
    index = folder / 'model.safetensors.index.json'
    if index.is_file():
        if index.stat().st_size > 32 * 1024**2:
            raise Problem('weights')
        try:
            expected = set(json.loads(index.read_text())['weight_map'].values())
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            raise Problem('weights') from exc
        if expected != {p.name for p in weights}:
            raise Problem('weights')
    elif len(weights) != 1 or weights[0].name != 'model.safetensors':
        raise Problem('weights')
    layers = {}
    parameters = unquantized = 0
    try:
        for shard in weights:
            with safe_open(shard, framework='numpy') as tensors:
                for key in tensors.keys():  # noqa: SIM118 - safe_open is not iterable
                    shape = tensors.get_slice(key).get_shape()
                    n = math.prod(shape)
                    parameters += n
                    if len(shape) != 2 or any(x in key for x in ('embed', 'lm_head', 'wte')):
                        unquantized += n
                    elif key.endswith('.weight'):
                        name = key.split('.')[-2]
                        layers[name] = layers.get(name, 0) + 8 * sum(shape)
    except (SafetensorError, OSError) as exc:
        raise Problem('weights') from exc
    targets = next(
        (
            group
            for group in (['q_proj', 'v_proj'], ['c_attn'], ['query_key_value'])
            if all(k in layers for k in group)
        ),
        None,
    )
    if not targets:
        raise Problem('architecture')

    if vision:
        if not (folder/'preprocessor_config.json').is_file() and not (folder/'processor_config.json').is_file():
            raise Problem('processor')
        cfg=cfg.get('text_config') or cfg

    def size(k, alt, default):
        value = cfg.get(k, cfg.get(alt, default))
        if type(value) != int or not 1 <= value <= 100000000:
            raise Problem('architecture')
        return value

    return {
        'params': parameters,
        'fixed': unquantized,
        'adapter': sum(layers[k] for k in targets),
        'targets': targets,
        'hidden': size('hidden_size', 'n_embd', 4096),
        'layers': size('num_hidden_layers', 'n_layer', 32),
        'vocab': size('vocab_size', 'n_vocab', 128000),
        'context': size('max_position_embeddings', 'n_positions', 1024),
        'files': [signature(p) for p in files],
    }


def precision(index):
    try:
        value = subprocess.check_output(
            ['nvidia-smi', '-i', str(index), '--query-gpu=compute_cap', '--format=csv,noheader'],
            timeout=3,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        if float(value.strip()) >= 8:
            return 'bf16'
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return 'fp16'


def estimate(model, context, rl, quantized):
    # Frozen weights, rank-8 trainable matrices and AdamW states, then peak working memory.
    fixed = model['fixed']
    weights = (fixed * 4 + (model['params'] - fixed) * 0.7 if quantized else model['params'] * 2) / GIB
    static = weights + model['adapter'] * 16 / GIB
    batch = 4 if rl else 1
    hidden = model['hidden'] * context
    activations = (
        batch * (hidden * model['layers'] * 4 + hidden * 48 + model['vocab'] * context * 6) / GIB
    )
    return [round(static + 1 + activations * 0.5, 2), round(static * 1.12 + 2 + activations * 1.4, 2)]


def previous_timing(root, config):
    keys = (
        'stage',
        'base_model_path',
        'dataset_path',
        'gpu_ids',
        'seq_len',
        'tuning_method',
        'mixed_precision',
        'batch_size',
        'gradient_accumulation',
        'training_backend',
        'sft_data_format',
        'grpo_group_size',
        'grpo_max_new_tokens',
        'grpo_train_batch_size',
        'grpo_prompt_batch_size',
    )
    for folder in sorted((root / '.runs').glob('20*'), reverse=True)[:60]:
        try:
            old = json.loads((folder / 'config.json').read_text())
            if any(k in config and old.get(k) != config[k] for k in keys):
                continue
            metrics = json.loads((folder / 'metrics.json').read_text())
            steps = metrics['current_step']
            if steps >= 3 and metrics['status'] == 'completed' and metrics['elapsed_seconds'] > 0:
                seconds = metrics['elapsed_seconds'] * config['max_steps'] / steps
                if math.isfinite(seconds):
                    return max(1, round(seconds))
        except (OSError, TypeError, KeyError, AttributeError, ValueError):
            continue
    return None


def build(root, request, *, vision=False):
    folder = (root / Path(request.model_path).expanduser()).resolve()
    path = (root / Path(request.dataset_path).expanduser()).resolve()
    data = {} if vision else sample(path, request.recipe)
    model = inspect_model(folder,vision=vision)
    hw = hardware(root)
    gpus = [g for g in hw['gpus'] if g['free_gib'] is not None]
    gpu = (
        next((g for g in gpus if g['id'] == request.gpu), None)
        if request.gpu is not None
        else max(gpus, key=lambda g: g['free_gib'], default=None)
    )
    if not gpu:
        raise Problem('gpu')
    rl = request.recipe == 'grpo'
    context = min(model['context'], 1024)
    if context < 256:
        raise Problem('context')
    # Leave additional space for the frozen image tower and processor outputs.
    reserve = 1.5 if vision else 0
    free = gpu['free_gib'] - reserve
    lora = estimate(model, context, rl, False)
    quantized = lora[1] > free
    memory = estimate(model, context, rl, True) if quantized else lora
    if quantized and memory[1] >= lora[1]:
        memory, quantized = lora, False
    config = {
        'stage': 'grpo' if rl else 'sft',
        'model_type': 'hf',
        'model_path': str(folder),
        'base_model_path': str(folder),
        'dataset_path': str(path),
        'training_backend': 'models-at-home',
        'gpu_ids': [gpu['id']],
        'seq_len': context,
        'mixed_precision': precision(gpu['id']),
        'batch_size': 1,
        'gradient_accumulation': 1,
        'training_mode': 'steps',
        'lr_scheduler': 'cosine',
        'optimizer': 'adamw',
        'max_steps': request.steps,
        'warmup_steps': min(5, request.steps // 10),
        'learning_rate': 1e-5 if rl else 2e-4,
        'log_every': 1,
        'save_every': request.steps,
        'use_lora': True,
        'tuning_method': 'qlora' if quantized else 'lora',
        'lora_r': 8,
        'lora_rank': 8,
        'lora_alpha': 16,
        'lora_dropout': 0.0,
        'lora_target_modules': model['targets'],
        'merge_lora': False,
        'use_flash_attention': False,
        'flash_attention': False,
        'use_liger': False,
        'liger_kernel': False,
        'liger_fused_ce': False,
    }
    if rl:
        config.update(
            grpo_dataset_path=str(path),
            grpo_algorithm='grpo',
            grpo_group_size=4,
            grpo_prompt_batch_size=1,
            grpo_train_batch_size=4,
            grpo_max_new_tokens=128,
            grpo_reward_fn='exact_match',
            grpo_temperature=1.0,
            grpo_max_prompts=request.steps,
            grpo_kl_weight=0.0,
            policy_auto_scoring=True,
        )
    else:
        config.update(
            sft_max_seq_length=context,
            sft_data_format=request.recipe,
            sft_train_on_completions_only=True,
        )
    adapter = round(model['adapter'] * 4 / 2**20, 2)
    # PEFT can include both embedding matrices if the tokenizer extends the base.
    adapter_max = round(adapter + model['vocab'] * model['hidden'] * 8 / 2**20, 2)
    disk = round(0.5 + (adapter * 6 + adapter_max * 2) / 1024, 2)
    issue = (
        'memory'
        if memory[1] > free
        else 'disk'
        if hw['disk_free_gib'] is not None and disk > hw['disk_free_gib']
        else None
    )
    key = json.dumps([config, model['files'], signature(path), gpu['uuid']], sort_keys=True)
    return {
        'config': config,
        'id': hashlib.sha256(key.encode()).hexdigest(),
        'issue': issue,
        'gpu': {'id': gpu['id'], 'name': gpu['name'], 'free': round(gpu['free_gib'], 2), 'total': gpu['total_gib']},
        'data': data,
        'memory': [round(v + reserve, 2) for v in memory],
        'lora_memory': [round(v + reserve, 2) for v in lora],
        'adapter_mib': adapter,
        'adapter_max_mib': adapter_max,
        'disk': disk,
        'disk_free': hw['disk_free_gib'],
        'params': model['params'],
        'seconds': previous_timing(root, config),
    }
