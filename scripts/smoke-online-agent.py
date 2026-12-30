"""Offline agent proof with a local instruction model, real tools and optional async GPU."""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


MIXES = {
    'mixed': [('warehouse', 20), ('inventory', 10), ('calculator', 10)],
    'advanced': [('linked', 14), ('invoice', 13), ('dispatch', 13)],
    'all': [
        ('warehouse', 6),
        ('inventory', 7),
        ('calculator', 6),
        ('linked', 7),
        ('invoice', 7),
        ('dispatch', 7),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument(
        '--scenario',
        default='warehouse',
        choices=['warehouse', 'inventory', 'calculator', 'linked', 'invoice', 'dispatch', *MIXES],
    )
    parser.add_argument(
        '--sft-steps', type=int, default=0, help='Warm up on training dialogues before GRPO'
    )
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--validation', type=int, default=4)
    parser.add_argument(
        '--transfer', type=int, default=0, help='Paired transfer cases per family (0–24)'
    )
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--rollout-gpu', type=int)
    parser.add_argument('--engine', choices=['transformers', 'vllm', 'sglang'], default='transformers')
    parser.add_argument('--mode', choices=['sync', 'async', 'corrected'], default='async')
    parser.add_argument('--data-seed', type=int, default=42)
    parser.add_argument('--backend', choices=['models-at-home', 'unsloth'], default='models-at-home')
    parser.add_argument(
        '--round-steps', type=int, default=0, help='Regenerate mixed tasks after each N updates'
    )
    parser.add_argument('--curriculum', action='store_true', help='Adapt sampling on a mixed dataset')
    parser.add_argument('--verify-resume', action='store_true')
    parser.add_argument(
        '--notebook', action='store_true', help='Execute the exported pipeline in IPython'
    )
    args = parser.parse_args()
    if not 0 <= args.sft_steps <= 40 or not 0 <= args.transfer <= 24:
        parser.error('Choose 0–40 SFT steps and 0–24 transfer cases per family')
    if args.backend == 'unsloth' and args.rollout_gpu is not None:
        parser.error('Unsloth uses local generation')
    if args.round_steps and not args.curriculum:
        parser.error('Automatic rounds require --curriculum')
    if args.curriculum and args.scenario not in MIXES:
        parser.error('--curriculum requires --scenario mixed, advanced or all')
    if not args.model.is_dir() or args.steps < 2 or not 1 <= args.validation <= 512:
        parser.error(
            'Expected an existing local model directory, at least two steps and 1–512 validation tasks'
        )
    with tempfile.TemporaryDirectory(prefix='mah-online-proof-') as name:
        os.environ.update(
            MODELS_AT_HOME_ROOT=name,
            MAH_LLM_PYTHON=sys.executable,
            HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',
            CUDA_DEVICE_ORDER='PCI_BUS_ID',
            OMP_NUM_THREADS='2',
            MKL_NUM_THREADS='2',
        )
        if args.verify_resume and args.rollout_gpu is not None and args.engine != 'transformers':
            parser.error('--verify-resume requires local or Transformers generation')
        from fastapi.testclient import TestClient

        from backend.api import app
        from backend.services import processes

        client = TestClient(app)

        def post(route, body):
            response = client.post('/api/training/' + route, json=body)
            if response.is_error:
                raise RuntimeError(f'{route}: {response.status_code} {response.text[:1200]}')
            return response.json()

        if args.scenario in MIXES:
            families = len(MIXES[args.scenario])
            if args.validation < families:
                parser.error('Mixed evaluation needs at least one validation task per family')
            mix = [
                {
                    'scenario': name,
                    'count': count,
                    'validation': (args.validation + families - 1 - i) // families,
                }
                for i, (name, count) in enumerate(MIXES[args.scenario])
            ]
            data = post(
                'online-environments',
                {'seed': args.data_seed, 'mix': mix, 'demonstrations': bool(args.sft_steps)},
            )
        else:
            data = post(
                'online-environments',
                {
                    'scenario': args.scenario,
                    'seed': args.data_seed,
                    'count': 40,
                    'demonstrations': bool(args.sft_steps),
                    'validation': args.validation,
                },
            )
        config = {
            'stage': 'grpo',
            'model_path': str(args.model.resolve()),
            'dataset_path': data['train'],
            'val_data_path': data['validation'],
            'policy_turns': max(4 if args.transfer else 1, data['turns']),
            'policy_transfer_count': args.transfer,
            'policy_eval_limit': args.validation,
            'training_backend': args.backend,
            'tuning_method': 'lora',
            'use_lora': True,
            'lora_r': 8,
            'lora_alpha': 16,
            'lora_dropout': 0.0,
            'lora_target_modules': ['q_proj', 'v_proj'],
            'mixed_precision': 'bf16',
            'gpu_ids': [args.gpu_id],
            'learning_rate': 1e-4,
            'max_steps': args.steps,
            'warmup_steps': 0,
            'policy_auto_scoring': True,
            'policy_curriculum': args.curriculum,
            'policy_record_observations': True,
            'policy_deterministic': args.verify_resume,
            'grpo_algorithm': 'grpo',
            'grpo_prompt_batch_size': 1,
            'grpo_group_size': 4,
            'grpo_train_batch_size': 4,
            'gradient_accumulation': 1,
            'grpo_max_new_tokens': 160 if data['turns'] > 4 else (128 if args.transfer else 96),
            'grpo_max_prompts': args.steps,
            'grpo_kl_weight': 0.02,
            'grpo_reward_fn': 'exact_match',
            'grpo_temperature': 1.0,
            'save_every': args.steps // 2 if args.verify_resume else args.steps,
            'log_every': 1,
            'merge_lora': False,
            'seq_len': 512,
            'use_liger': False,
            'use_flash_attention': False,
            'grad_checkpoint': True,
        }
        if args.round_steps:
            config.update(policy_round_steps=args.round_steps, eval_steps=args.round_steps)
        if args.rollout_gpu is not None:
            config.update(
                policy_rollout_gpu=args.rollout_gpu,
                policy_rollout_engine=args.engine,
                policy_rollout_mode=args.mode,
            )

        def notebook_run():
            from contextlib import chdir

            from IPython.core.interactiveshell import InteractiveShell

            notebook = post('notebook/llm', config)
            shell = InteractiveShell.instance()
            with chdir(name):
                for cell in notebook['cells']:
                    if cell['cell_type'] == 'code':
                        source = cell['source']
                        if source.startswith('START_TRAINING = False'):
                            source = source.replace('START_TRAINING = False', 'START_TRAINING = True', 1)
                        shell.run_cell(source, store_history=False).raise_error()
            update = shell.user_ns['update']
            assert update and update['rows'] and update['tokens'] > 0
            assert any(not all(row['mask']) for row in update['rows']), (
                'Missing environment observations'
            )
            assert any(
                update['groups'][row['group']].get('messages')
                and row.get('calls')
                and not row['more_calls']
                and all('observation' in call for call in row['calls'])
                for row in update['rows']
            ), 'No replayable trajectory in final update'
            result = shell.user_ns['result']
            [run] = list((result / 'models-at-home/.runs').glob('*/metrics.json'))
            metrics = json.loads(run.read_text())
            output = json.loads(run.with_name('config.json').read_text())['output_dir']
            print('PASS exported notebook training and step inspection')
            return metrics, Path(output)

        def train(payload):
            run = Path(name) / '.runs' / post('start', payload)['run_id']
            deadline = time.monotonic() + 1200
            while processes.is_running(run):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Online GRPO timed out')
                time.sleep(0.25)
            metrics = json.loads((run / 'metrics.json').read_text())
            if metrics['status'] != 'completed':
                raise RuntimeError((run / 'stderr.log').read_text()[-3000:])
            return metrics, Path(json.loads((run / 'config.json').read_text())['output_dir'])

        try:
            if args.sft_steps:
                import math

                warmup, directory = train(
                    {
                        'stage': 'sft',
                        'model_path': config['model_path'],
                        'dataset_path': data['demonstrations'],
                        'training_backend': 'models-at-home',
                        'tuning_method': 'lora',
                        'use_lora': True,
                        'merge_lora': True,
                        'lora_r': 8,
                        'lora_alpha': 16,
                        'lora_target_modules': ['q_proj', 'v_proj'],
                        'batch_size': 1,
                        'gradient_accumulation': 1,
                        'max_steps': args.sft_steps,
                        'warmup_steps': 2,
                        'learning_rate': 2e-4,
                        'save_every': args.sft_steps,
                        'log_every': 1,
                        'mixed_precision': 'bf16',
                        'gpu_ids': [args.gpu_id],
                        'seq_len': 512,
                        'sft_max_seq_length': 512,
                        'sft_data_format': 'chat',
                        'sft_train_on_completions_only': True,
                    }
                )
                assert warmup['current_step'] == args.sft_steps
                losses = warmup['loss_history']
                assert losses and all(map(math.isfinite, losses))
                merged = directory / 'final_model'
                assert (merged / 'config.json').is_file(), list(merged.iterdir())
                config['model_path'] = str(merged)
                print(
                    'PASS native SFT dialogues',
                    args.sft_steps,
                    'loss',
                    losses[0],
                    losses[-1],
                    flush=True,
                )
            metrics, out = notebook_run() if args.notebook else train(config)
            stats = metrics['policy_stats']
            assert metrics['current_step'] == args.steps and stats['episodes'] == args.steps * 4
            assert len(stats['history']) >= 2 and stats['history'][-1]['count'] == args.validation
            for key, point in [
                ('baseline_cases', stats['history'][0]),
                ('latest_cases', stats['history'][-1]),
            ]:
                cases = stats[key]
                assert (
                    len(cases) == args.validation and sum(c['passed'] for c in cases) == point['passed']
                )
                assert all('tools' in case for case in cases)
                if args.scenario in MIXES:
                    from backend.services.environments.online import SCENARIOS

                    assert {c['task'] for c in cases} == {
                        SCENARIOS[k].name for k, _ in MIXES[args.scenario]
                    }
            if args.rollout_gpu is not None:
                assert (
                    metrics['rollout_gpu'] == args.rollout_gpu
                    and metrics['rollout_backend'] == args.engine
                )
                if args.mode != 'sync':
                    assert metrics['policy_correction']['lag'] == int(args.mode == 'async')
            print(
                json.dumps(
                    {
                        'scenario': args.scenario,
                        'sft_steps': args.sft_steps,
                        'backend': args.backend,
                        'data_seed': args.data_seed,
                        'training_gpu': args.gpu_id,
                        'rollout_gpu': args.rollout_gpu,
                        'model': args.model.name,
                        'engine': metrics.get('rollout_backend', 'local'),
                        'correction': metrics.get('policy_correction'),
                        'tools': stats.get('tools', {}),
                        'episodes': stats['episodes'],
                        'goals': stats.get('goals', 0),
                        'mixed_groups': stats['groups'] - stats['uniform'],
                        'history': stats['history'],
                        'elapsed_seconds': metrics['elapsed_seconds'],
                    },
                    indent=2,
                ),
                flush=True,
            )
            if args.transfer:
                pairs = stats['transfer']['pairs']
                assert len(pairs) == args.transfer * 3 and stats['transfer']['step'] == args.steps
                for task in ('catalog', 'access', 'index'):
                    group = [p for p in pairs if p['task'] == task]
                    assert len(group) == args.transfer
                    print(
                        'Transfer',
                        task,
                        {k: sum(p[k]['passed'] for p in group) for k in ('before', 'after')},
                    )
            if args.curriculum:
                assert sum(row['groups'] for row in stats['curriculum'].values()) == args.steps
                print('Curriculum', stats['curriculum'])
            if args.round_steps:
                rounds = stats.get('rounds', [])
                assert len(rounds) == (args.steps - 1) // args.round_steps
                print('PASS automatic training rounds', rounds)
            if args.verify_resume:
                import torch
                from safetensors.torch import load_file

                checkpoint = out / f'checkpoint-{args.steps // 2}'
                replay, resumed = train({**config, 'resume_from_checkpoint': str(checkpoint)})

                def weights(directory):
                    return load_file(str(directory / 'final_model' / 'adapter_model.safetensors'))

                before, after = weights(out), weights(resumed)
                remaining = args.steps - args.steps // 2
                print(
                    'Max adapter delta:',
                    max((v - after[k]).abs().max().item() for k, v in before.items()),
                )
                for key in ('grad_norm_history', 'kl_history', 'reward_std_history', 'lr_history'):
                    expected = metrics[key][-remaining:]
                    actual = replay[key][-remaining:]
                    assert expected == actual, f'{key} changed on resume: {expected} vs {actual}'
                assert replay['policy_stats'].get('transfer') == stats.get('transfer')
                assert replay['policy_stats'].get('rounds') == stats.get('rounds')
                assert replay['policy_stats'].get('curriculum') == stats.get('curriculum')
                assert replay.get('policy_correction') == metrics.get('policy_correction')
                assert before.keys() == after.keys() and all(
                    torch.equal(value, after[k]) for k, value in before.items()
                )
                for key in ('tools', 'baseline_cases', 'latest_cases'):
                    assert replay['policy_stats'][key] == stats[key], f'{key} changed on resume'
                print('PASS identical adapter and tool counts after resume')
            if not stats.get('tools') or not stats.get('goals'):
                raise AssertionError(
                    'No successful interaction. Verify model instructions and tool formatting.'
                )
            if stats['groups'] == stats['uniform']:
                print('All groups tied. This checks interactions only, not a reward-driven improvement.')
        finally:
            processes.shutdown()


if __name__ == '__main__':
    main()
