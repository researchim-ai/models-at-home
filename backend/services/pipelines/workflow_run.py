"""Execute the same serial workflow inside Studio or an exported notebook."""

import atexit
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from backend.paths import atomic_json
from backend.services import processes
from backend.services.pipelines.workflow_data import prepare


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def engine(plan):
    if plan.get('modality') == 'vlm':
        from backend.routes import vlm

        return vlm, vlm.VLMTrainingRequest, vlm._normalize_and_validate_vlm_config
    from backend.routes import training

    return training, training.TrainingRequest, training._normalize_and_validate_training_config


def request(plan, folder, stage):
    cfg = plan['stages'][stage]
    _, schema, _ = engine(plan)
    return schema.model_validate(
        {
            **cfg,
            'model_path': plan['model_path'],
            'base_model_path': plan['model_path'],
            'dataset_path': str(folder / 'data' / f'{stage}.jsonl'),
            'seed': plan['seed'],
            'experiment_name': f'Pipeline {folder.name[:8]} · {stage}',
        }
    )


def checksum(adapter):
    h = hashlib.sha256()
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        with (adapter / name).open('rb') as stream:
            h.update(hashlib.file_digest(stream, 'sha256').digest())
    return h.hexdigest()


def train(plan, folder, stage, previous, publish):
    req = request(plan, folder, stage)
    training, _, _ = engine(plan)
    launch = training.launch_training(req, initial_adapter=previous)
    run = training.RUNS_DIR / launch['run_id']
    output = Path(read(run / 'config.json')['output_dir']) / 'final_model'

    def progress():
        metrics = read(run / 'metrics.json')
        stats = metrics.get('policy_stats') or {}
        norms = metrics.get('grad_norm_history') or []
        return metrics, {
            'groups': stats.get('groups'),
            'uniform': stats.get('uniform'),
            'max_grad_norm': max(norms, default=None),
            'reward': metrics.get('current_reward'),
            'run_id': run.name,
            'step': metrics.get('current_step', metrics.get('step', 0)),
            'loss': metrics.get('current_loss', metrics.get('loss')),
            'total': req.max_steps,
        }

    last = None
    try:
        while processes.is_running(run):
            _, current = progress()
            if current != last:
                publish(stage, current)
                last = current
            time.sleep(0.5)
    except BaseException:
        processes.stop(run)
        raise
    metrics, current = progress()
    if metrics.get('status') != 'completed':
        if metrics.get('status') == 'stopped':
            raise InterruptedError('Training stopped')
        raise RuntimeError(
            metrics.get('error') or (run / 'stderr.log').read_text(errors='replace')[-1400:]
        )
    return dict(**current, adapter=str(output), sha256=checksum(output))


def evaluate(plan, folder, completed, publish):
    cfg = next(iter(plan['stages'].values()))
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg['gpu_ids'][0])
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.manual_seed(plan['seed'])
    dtype = torch.bfloat16 if cfg['mixed_precision'] == 'bf16' else torch.float16
    options = {'device_map': {'': 0}, 'dtype': dtype, 'local_files_only': True}
    if cfg['tuning_method'] == 'qlora':
        options['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    vision = plan.get('modality') == 'vlm'
    if vision:
        from .workflow_vision import encode_vision, load_vision, thumbnail

        model, processor = load_vision(plan, cfg)
        tokenizer = processor.tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(plan['model_path'], local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(plan['model_path'], **options)
    rows = [
        json.loads(line)
        for line in (folder / 'data/test.jsonl').read_text(encoding='utf-8').splitlines()
    ]
    scores = {}
    variants = ['base', *plan['stages']]
    for index, key in enumerate(variants):
        if index == 1:
            model = PeftModel.from_pretrained(model, completed[key]['adapter'], adapter_name=key)
        elif index > 1:
            model.load_adapter(completed[key]['adapter'], adapter_name=key)
            model.set_adapter(key)
        model.eval()
        correct = 0
        with torch.inference_mode():
            for i, row in enumerate(rows):
                if vision:
                    inputs = encode_vision(processor, folder, row, model.device, cfg)
                else:
                    text = row['prompt']
                    if tokenizer.chat_template:
                        text = tokenizer.apply_chat_template(
                            [{'role': 'user', 'content': text}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    inputs = tokenizer(
                        text, return_tensors='pt', add_special_tokens=not tokenizer.chat_template
                    ).to(model.device)
                length = inputs.input_ids.size(1)
                if length + 64 > cfg['seq_len']:
                    raise ValueError(f'Test prompt {i + 1} exceeds the pipeline context budget.')
                response = model.generate(
                    **inputs,
                    max_new_tokens=64,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id,
                )
                answer = tokenizer.decode(response[0, length:], skip_special_tokens=True).strip()
                matched = answer == row['answer']
                row.setdefault('predictions', {})[key] = {'answer': answer, 'correct': matched}
                correct += int(matched)
                publish(
                    'evaluate',
                    {
                        'model': key,
                        'step': index * len(rows) + i + 1,
                        'total': len(rows) * len(variants),
                        'scores': scores,
                    },
                )
        scores[key] = correct / len(rows)
    if vision:
        for row in rows:
            row['prompt'] = row.pop('question')
            row['thumbnail'] = thumbnail(folder / 'data' / row['image'])
    atomic_json(folder / 'comparison.json', {'scores': scores, 'rows': rows})
    return {'scores': scores, 'count': len(rows), 'report': str(folder / 'comparison.json')}


def execute(plan, folder, *, check=False, completed=None):
    if plan.get('modality') != 'vla' and list(plan['stages']) not in (
        ['sft'],
        ['grpo'],
        ['sft', 'grpo'],
    ):
        raise ValueError('Expected SFT followed by post-training, or just one training stage')
    folder = folder.resolve()
    completed = dict(completed or {})
    path = folder / 'metrics.json'

    def publish(stage, current=None, status='running', error=None):
        info = {
            'status': status,
            'stage': stage,
            'current': current or {},
            'completed': completed,
            'error': error,
        }
        atomic_json(path, info)
        print(stage, current or status, flush=True)

    if plan.get('modality') == 'vla':
        from .workflow_action import execute_action

        return execute_action(plan, folder, completed, publish, check)

    stage = 'data'
    try:
        publish(stage)
        completed['data'] = prepare(plan, folder / 'data')
        for key in plan['stages']:
            config = request(plan, folder, key).model_dump()
            _, _, normalize = engine(plan)
            normalize(config)
        if plan.get('benchmark'):
            from .workflow_benchmark import check_runtime

            check_runtime()
        if check:
            print('Validated', {k: v for k, v in completed['data'].items() if k != 'image'}, flush=True)
            return
        previous = None
        for stage in plan['stages']:
            if stage in completed:
                saved = completed[stage]
                if checksum(Path(saved['adapter'])) != saved['sha256']:
                    raise ValueError(f'{stage} adapter changed. Repeat this stage.')
            else:
                publish(stage)
                completed[stage] = train(plan, folder, stage, previous, publish)
            previous = completed[stage]['adapter']
        if plan['holdout'] and 'evaluate' not in completed:
            stage = 'evaluate'
            publish(stage)
            completed[stage] = evaluate(plan, folder, completed, publish)
        if plan.get('benchmark'):
            from .workflow_benchmark import run as benchmark

            stage = 'benchmark'
            publish(stage)
            completed[stage] = benchmark(plan, folder, previous, publish)
        publish(stage, status='completed')
        print('Final adapter', previous, flush=True)
        if 'evaluate' in completed:
            print('Exact match', completed['evaluate']['scores'], flush=True)
    except BaseException as exc:
        status = 'stopped' if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else 'error'
        publish(stage, status=status, error=str(exc)[-1800:])
        raise


def main():
    atexit.register(processes.shutdown)
    folder = Path(sys.argv[1])
    job = read(folder / 'job.json')
    execute(job['plan'], folder, completed=job.get('reuse'))


if __name__ == '__main__':
    main()
