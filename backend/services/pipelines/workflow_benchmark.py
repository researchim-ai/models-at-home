"""Bounded text evaluation using Studio's lm-eval runner and the final adapter."""

import gc
import json
import os
from importlib.metadata import PackageNotFoundError, version

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.services.benchmarking.catalog import TASKS, VERSION

SUITE = (
    'arc_easy',
    'arc_challenge',
    'hellaswag',
    'winogrande',
    'boolq',
    'truthfulqa_mc2',
    'piqa',
    'belebele_rus_Cyrl',
    'gsm8k',
)


class Benchmark(BaseModel):
    model_config = ConfigDict(extra='forbid')
    tasks: list[str] = Field(min_length=1, max_length=5)
    limit: int = Field(default=10, ge=1, le=500)
    device: str = Field(default='cuda', pattern='^(cpu|cuda)$')

    @model_validator(mode='after')
    def validate_tasks(self):
        if len(set(self.tasks)) != len(self.tasks) or any(
            t not in SUITE or TASKS[t]['engine'] != 'lm_eval' for t in self.tasks
        ):
            raise ValueError('Select unique workflow benchmark tasks')
        return self


def check_runtime():
    try:
        if version('lm_eval') == VERSION:
            return
    except PackageNotFoundError:
        pass
    raise ValueError(f'Install lm-eval {VERSION} in the training runtime via Benchmarking.')


def summary(path):
    report = json.loads(path.read_text(encoding='utf-8'))
    return {
        key: report[key]
        for key in (
            'status',
            'rows',
            'tasks',
            'protocol',
            'protocol_sha256',
            'harness_version',
            'elapsed_seconds',
        )
    }


def run(plan, folder, adapter, publish):
    from backend.services.benchmarking import runner

    benchmark = Benchmark.model_validate(plan['benchmark'])
    check_runtime()
    cfg = next(iter(plan['stages'].values()))
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    if benchmark.device == 'cuda':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg['gpu_ids'][0])
    # Release the reference cycle held by PEFT before loading the final adapter in FP16.
    gc.collect()
    if benchmark.device == 'cuda':
        import torch

        torch.cuda.empty_cache()
    out = folder / 'benchmark'
    out.mkdir(exist_ok=True)
    config = dict(
        **benchmark.model_dump(),
        model_path=str(adapter),
        _adapter_base=plan['model_path'],
        seed=plan['seed'],
        batch_size=1,
        context_tokens=cfg['seq_len'],
        max_new_tokens=min(256, cfg['seq_len'] // 2),
        num_fewshot=0,
        apply_chat_template=False,
        generation_policy='controlled',
        sampling='greedy',
        overflow_policy='error',
        log_samples=True,
        max_export_mb=32,
        max_trace_mb=32,
    )

    def progress(item):
        publish(
            'benchmark',
            {
                'step': item.get('completed_tasks', 0),
                'total': len(benchmark.tasks),
                'task': item.get('current_task'),
                'requests': item.get('completed_requests', 0),
            },
        )

    try:
        result = runner.run(config, out, progress, lambda: False)
    except ValueError as exc:
        if not (out / 'result.json').exists():
            raise
        raise RuntimeError(f'{exc} · {out}') from exc
    if result['status'] != 'completed':
        raise RuntimeError('Some benchmarks failed. Inspect the per-task results and retry.')
    return {
        'step': len(result['tasks']),
        'total': len(benchmark.tasks),
        'report': str(out / 'result.json'),
    }
