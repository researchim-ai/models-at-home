"""Launch with torchrun on every participating machine. One rank per device."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument(
        '--transport',
        choices=['nccl', 'gloo'],
        default='nccl',
        help='Use gloo for GPUs without peer access. Gradients are staged in host memory.',
    )
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) < 2:
        parser.error('Launch at least two processes with torchrun')
    if args.cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    else:
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = visible.split(',')[local] if visible else str(local)
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / 'models-at-home')]
    work = args.output.resolve() / f'rank-{rank}'
    work.mkdir(parents=True, exist_ok=False)
    os.environ['MODELS_AT_HOME_ROOT'] = str(work)
    from backend.routes.training import TrainingRequest, _normalize_and_validate_training_config
    from backend.services.trainers.replicas import Replicas, validate_config
    from backend.services.llm_native_trainer import NativeLLMTrainer
    from homellm.training.vlm_common import MetricsLogger
    import torch.distributed as dist

    cfg = TrainingRequest(**json.loads(args.config.read_text(encoding='utf-8'))).model_dump()
    cfg.update(gpu_ids=[] if args.cpu else [0], ui_run_dir=str(work), output_dir=str(work / 'weights'))
    validate_config(cfg)
    _normalize_and_validate_training_config(cfg)
    if cfg['llm_grpo_worker_version'] != 1:
        parser.error('Native worker required')
    Path(cfg['output_dir']).mkdir()
    (work / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')
    metrics = MetricsLogger(work / 'metrics.json')
    dist.init_process_group('gloo' if args.cpu else args.transport, timeout=timedelta(minutes=30))
    try:
        job = NativeLLMTrainer(cfg, metrics)
        job.replicas = Replicas(job)
        job.train()
        digest = hashlib.sha256()
        for p in job.replicas.params:
            digest.update(p.detach().float().cpu().contiguous().numpy().tobytes())
        job.replicas.check_same(job, digest.hexdigest())
        if job.step != cfg['max_steps']:
            raise ValueError('Unexpected early termination')
        metrics.update(replicas_verified=True, adapter_sha256=digest.hexdigest())
        if rank == 0:
            print(
                'PASS synchronized GRPO',
                dist.get_world_size(),
                'ranks',
                job.step,
                'updates',
                digest.hexdigest(),
            )
    except Exception as exc:
        metrics.update(status='error', error=str(exc))
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
