"""Offline GPU mechanics tests for modern Qwen3-VL/Qwen3.5 architectures."""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.services.posttraining import REGISTRY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu-id', type=int, default=1)
    parser.add_argument('--optimizer', choices=['adamw','galore','adafactor','muon'], default='adamw')
    parser.add_argument('--method', choices=['full', 'lora', 'qlora'], default='full')
    parser.add_argument('--stage', choices=['vlm_sft', 'vlm_pretrain', 'vlm_grpo'], default='vlm_sft')
    parser.add_argument('--family', choices=['qwen3_vl', 'qwen3_5'], default='qwen3_vl')
    parser.add_argument('--backend', choices=['transformers', 'unsloth'], default='transformers')
    parser.add_argument('--auto-scoring',action='store_true')
    parser.add_argument('--scoring-batch', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--policy-params', type=json.loads, default={}, help='Method parameters as a JSON object')
    parser.add_argument('--algorithm', choices=tuple(REGISTRY), default='grpo')
    parser.add_argument('--model-path', help='Optional real pretrained local checkpoint instead of random tiny weights')
    parser.add_argument('--result', help='Write a compact machine-readable proof of the completed smoke')
    parser.add_argument('--reward-target', default='red', help='Reference answer for GRPO smoke')
    parser.add_argument('--reward-fn', choices=['exact_match', 'contains'], default='contains')
    parser.add_argument('--reward-lab', action='store_true', help='Exercise a weighted Reward Lab formula in native VLM GRPO')
    parser.add_argument('--verify-resume', action='store_true', help='Compare uninterrupted native run with resume from its step-2 checkpoint')
    parser.add_argument('--precision', choices=['no', 'bf16', 'fp16'])
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--verify-controls', action='store_true', help='Exercise best export and deterministic patience stop')
    parser.add_argument('--state-frames', action='store_true', help='Force a branching ACT episode and verify a real visual optimizer step')
    parser.add_argument('--agent', action='store_true', help='Exercise multi-turn VLM GRPO with optional LOOKUP and adaptive sampling')
    parser.add_argument('--holdout', action='store_true', help='Check one held-out greedy generation before and after each update')
    parser.add_argument('--verify-notebook', action='store_true', help='Also execute the exported policy notebook')
    parser.add_argument('--variant',choices=['lora','rslora','dora','loraplus','adalora'],default='lora')
    parser.add_argument('--all-linear',action='store_true',help='Use the default Studio target selection')
    args = parser.parse_args()
    if args.state_frames:
        if args.model_path or args.stage != 'vlm_grpo' or args.algorithm != 'grpo' or args.verify_notebook:
            parser.error('--state-frames requires tiny native vlm_grpo/grpo')
        args.agent = True
    if args.verify_controls:
        args.holdout = True
        if not args.stage.endswith('grpo') or getattr(args, 'verify_resume', False):
            parser.error('--verify-controls requires a standalone post-training run')
    if args.verify_notebook and args.preflight_only:
        parser.error('--verify-notebook trains the model and cannot be used with --preflight-only')
    if args.reward_lab and args.stage != 'vlm_grpo':
        parser.error('--reward-lab requires --stage vlm_grpo')
    with tempfile.TemporaryDirectory(prefix='mah-vlm-smoke-') as temporary:
        root = Path(temporary)
        os.environ.update(MODELS_AT_HOME_ROOT=temporary, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        if args.backend == 'unsloth':
            import unsloth
        import torch
        torch.manual_seed(3407)
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from PIL import Image
        from fastapi.testclient import TestClient
        from backend.api import app
        from backend.routes import vlm
        from backend.services import processes
        vocabulary = {word: index for index, word in enumerate([
            '[UNK]', '[PAD]', '[EOS]', '[BOS]', '<image>', '<user>', '<assistant>', 'what', 'color', 'red', 'square', '?',
            '<|image_pad|>', '<|vision_start|>', '<|vision_end|>', '<|video_pad|>'])}
        tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]',
                    eos_token='[EOS]', bos_token='[BOS]', additional_special_tokens=['<image>', '<user>', '<assistant>',
                        '<|image_pad|>', '<|vision_start|>', '<|vision_end|>', '<|video_pad|>'])
        template = ("{% for message in messages %}{{ '<' + message['role'] + '> ' }}"
            "{% for item in message['content'] %}{% if item['type'] == 'image' %}{{ '<image> ' }}"
            "{% else %}{{ item['text'] + ' ' }}{% endif %}{% endfor %}"
            "{% if message['role'] == 'assistant' %}{{ eos_token + ' ' }}{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<assistant> ' }}{% endif %}")
        tokenizer.chat_template = template
        from transformers import (Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor,
                                  Qwen2VLImageProcessor, Qwen3VLVideoProcessor, Qwen2TokenizerFast)
        template = template.replace('<image> ', '<|vision_start|><|image_pad|><|vision_end|> ')
        tokenizer.chat_template = template
        tokenizer = Qwen2TokenizerFast(tokenizer_object=tokenizer.backend_tokenizer, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]', bos_token='[BOS]', chat_template=template)
        if args.state_frames:
            tokenizer.add_tokens(['ACT open','red','blue','yellow','green','triangle','square','circle'])
        if REGISTRY[args.algorithm].mode in ('pairs', 'teacher'):
            # Keep toy words intact when reloading the processor as Qwen byte-level BPE.
            tokenizer.add_tokens(['red', 'square', 'blue'])
        processor = Qwen3VLProcessor(tokenizer=tokenizer, image_processor=Qwen2VLImageProcessor(
            size={'shortest_edge': 256, 'longest_edge': 256}, patch_size=2, temporal_patch_size=2, merge_size=2),
            video_processor=Qwen3VLVideoProcessor(), chat_template=template)
        vision = {'depth': 1, 'hidden_size': 32, 'intermediate_size': 64, 'out_hidden_size': 32,
                  'num_heads': 4, 'patch_size': 2, 'spatial_merge_size': 2, 'temporal_patch_size': 2,
                  'num_position_embeddings': 64, 'deepstack_visual_indexes': []}
        text = {'vocab_size': len(tokenizer), 'hidden_size': 32, 'intermediate_size': 64,
                'num_hidden_layers': 2, 'num_attention_heads': 4, 'num_key_value_heads': 2,
                'head_dim': 8, 'max_position_embeddings': 1024, 'pad_token_id': 1,
                'eos_token_id': 2, 'bos_token_id': 3,
                'rope_parameters': {'rope_type': 'default', 'mrope_section': [1, 1, 2]},
                'rope_scaling': {'rope_type':'default','mrope_section':[1,1,2]}}
        config_class, model_class = Qwen3VLConfig, Qwen3VLForConditionalGeneration
        if args.family == 'qwen3_5':
            from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
            config_class, model_class = Qwen3_5Config, Qwen3_5ForConditionalGeneration
            vision.pop('deepstack_visual_indexes')
            text.update(layer_types=['linear_attention', 'full_attention'],
                        linear_num_key_heads=2, linear_num_value_heads=2,
                        linear_key_head_dim=8, linear_value_head_dim=8,
                        rope_parameters={'rope_type': 'default', 'mrope_section': [1, 1, 2],
                                         'partial_rotary_factor': 1.0})
        config = config_class(vision_config=vision, text_config=text,
                              image_token_id=12, vision_start_token_id=13, vision_end_token_id=14, video_token_id=15)
        base = root / 'model'
        model_class(config).save_pretrained(base)
        processor.save_pretrained(base)
        if args.model_path:
            base = Path(args.model_path).resolve()
        dataset = root / 'datasets' / 'tiny'
        dataset.mkdir(parents=True)
        Image.new('RGB', (16, 16), 'red').save(dataset / 'red.png')
        data = dataset / 'data.jsonl'
        mode = REGISTRY[args.algorithm].mode if args.stage == 'vlm_grpo' else 'rollout'
        targets = {'answer': args.reward_target if args.stage == 'vlm_grpo' else 'red square'}
        if mode == 'pairs':
            targets = {'chosen': 'red', 'rejected': 'blue square'}
        elif mode == 'teacher':
            targets = {'teacher_response': 'red'}
        if args.agent:
            if args.stage != 'vlm_grpo' or args.algorithm != 'grpo':
                parser.error('--agent requires --stage vlm_grpo --algorithm grpo')
            targets.update(policy_tools=['LOOKUP'],lookup={'color':'red'})
            data.write_text(''.join(json.dumps(dict(image='red.png', question='what color ?',
                task_name=task, **targets)) + '\n' for task in ['color-a','color-b']*4))
        else:
            data.write_text((json.dumps({'image': 'red.png', 'question': 'what color ?', **targets}) + '\n') * 8)
        client = TestClient(app)
        if args.state_frames:
            generated = client.post('/api/vlm/visual-tasks', json=dict(seed=42,count=8,validation=2))
            assert generated.status_code==200,generated.text
            data = Path(generated.json()['train'])
            expected = json.loads(data.read_text().splitlines()[0])['answer']
        def completed(run_id):
            run = root / '.runs' / run_id
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                result = client.get(f'/api/training/runs/{run_id}').json()
                if result['status'] == 'error':
                    raise AssertionError((run / 'stderr.log').read_text()[-7000:])
                if result['status'] == 'completed' and not processes.is_running(run):
                    metrics = json.loads((run / 'metrics.json').read_text())
                    assert metrics['loss_history'] and all(math.isfinite(loss) for loss in metrics['loss_history']), metrics
                    return result
                time.sleep(.25)
            raise AssertionError((run / 'stderr.log').read_text()[-7000:])
        try:
            settings = {'stage': args.stage, 'seed': args.seed, 'model_path': str(base),
                'dataset_path': str(data), 'batch_size': 1, 'gradient_accumulation': 1, 'max_steps': 2,
                'warmup_steps': 0, 'seq_len': 512, 'save_every': 1, 'log_every': 1,
                'mixed_precision': 'bf16' if args.backend == 'unsloth' or args.method == 'qlora' else 'no', 'gpu_ids': [args.gpu_id],
                'training_backend': args.backend, 'grpo_algorithm': args.algorithm, 'policy_params': args.policy_params,
                'policy_auto_scoring': args.auto_scoring,
                'grpo_scoring_batch_size': args.scoring_batch,
                'grpo_group_size': 8, 'grpo_max_new_tokens': 8, 'grpo_reward_fn': args.reward_fn, 'grpo_kl_weight': 0.04,
                'optimizer': args.optimizer, 'galore_rank': 4, 'tuning_method': args.method, 'use_lora': args.method != 'full', 'lora_r': 2, 'lora_alpha': 4,
                'lora_target_modules': ['q_proj', 'v_proj'], 'gradient_checkpointing': True, 'use_flash_attention': False}
            if args.agent:
                settings.update(policy_turns=3, policy_curriculum=True, policy_record_observations=True)
            if args.state_frames:
                settings.update(grpo_max_new_tokens=96,grpo_group_size=2,grpo_reward_fn='exact_match',
                                val_data_path=generated.json()['validation'],policy_eval_limit=2)
            if args.all_linear:
                settings['lora_target_modules']=[]
            settings.update(peft_variant=args.variant,adalora_target_r=1)
            if args.variant=='adalora':
                settings.update(max_steps=4)
            if args.algorithm == 'ngu':
                settings.update(grpo_group_size=2, ngu_continue_prob=1.)
            if args.reward_lab:
                # The toy Qwen tokenizer can join tokens without spaces. Use substring
                # credit and a character bound so even unsegmented outputs vary.
                settings.update(grpo_reward_fn='exact_match', grpo_reward_recipe={'terms': [
                    {'id': 'contains', 'weight': 1.0},
                    {'id': 'regex', 'weight': -.3, 'param': '.{16}'},
                    {'id': 'repetition', 'weight': -.2},
                ]})
            if args.model_path:
                settings.update(seq_len=1024, min_pixels=4096, max_pixels=4096, mixed_precision='bf16')
            if args.precision:
                settings['mixed_precision'] = args.precision
            if args.holdout:
                validation = dataset / 'validation.jsonl'
                validation.write_text(json.dumps({'task_name': 'color', 'image': 'red.png', 'question': 'color ?', **targets}) + '\n')
                settings.update(val_data_path=str(validation), eval_steps=1)
                if args.verify_controls:
                    settings.update(max_steps=4, policy_patience=2, policy_min_delta=100.,
                                    policy_save_best=True, policy_token_budget=2048)
            preflight = client.post('/api/vlm/preflight', json=settings)
            assert preflight.status_code == 200 and preflight.json()['ready'], preflight.text
            assert preflight.json()['sample']['supervised_tokens'] > 0
            assert preflight.json()['datasets'][0]['valid_rows'] == 8
            assert not list((root / '.runs').glob('*/config.json')), 'Preflight launched a training worker'
            print('PASS processor-only preflight: images, CUDA, masks and targets before training', flush=True)
            if args.state_frames:
                from backend.services.vlm_native_trainer import NativeVLMTrainer
                from homellm.training.vlm_common import MetricsLogger
                from unittest.mock import patch
                cfg = vlm.VLMTrainingRequest(**settings).model_dump()
                vlm._normalize_and_validate_vlm_config(cfg)
                cfg.update(output_dir=str(root/'out'),ui_run_dir=str(root))
                trainer = NativeVLMTrainer(cfg, MetricsLogger(root/'metrics.json'))
                original = trainer.model.generate
                tokens = trainer.processor.tokenizer
                seen = []
                class Force:
                    def __call__(self, input_ids, scores):
                        scores.fill_(-float('inf'))
                        offset = input_ids.shape[1]-seen[-1][0]
                        words = ['ACT open',expected] if len(seen)==1 else [expected]
                        for i,word in enumerate(words):
                            scores[i,tokens.eos_token_id if offset else tokens.convert_tokens_to_ids(word)] = 0
                        return scores
                def generate(**kwargs):
                    seen.append((kwargs['input_ids'].size(1), len(kwargs['image_grid_thw'])))
                    return original(**kwargs,logits_processor=[Force()])
                with patch.object(trainer.model,'generate',generate):
                    added, scores = trainer._collect()
                assert added and scores.tolist()==[1,0], (scores,seen)
                assert [n for _,n in seen]==[1,2], seen
                good,bad = trainer.buffer.items
                assert len(good.vision_frames)==1 and not bad.vision_frames
                assert good.action_mask.sum()==4 and good.action_mask.numel()>20
                loss,kl,norm,_ = trainer._update()
                assert math.isfinite(loss) and norm>0
                print('PASS two-frame VLM GRPO, constrained generation, images per turn, rewards, gradient',seen,scores,norm)
                return
            if args.verify_notebook:
                from smoke_pipeline_notebook import verify_notebook
                settings.setdefault('grpo_algorithm', args.algorithm)
                verify_notebook(client, root, 'vlm', settings)
            if args.preflight_only:
                return
            response = client.post('/api/vlm/start', json=settings)
            assert response.status_code == 200, response.text
            run_id = response.json()['run_id']
            first = completed(run_id)
            assert first['current_step'] == (4 if args.variant=='adalora' else 2), first
            if args.variant=='adalora':
                final = Path(first['config']['output_dir'])/'final_model'
                from peft import PeftModel
                restored = PeftModel.from_pretrained(model_class.from_pretrained(base),final)
                assert restored.peft_config['default'].rank_pattern
                print('PASS AdaLoRA VLM reload',flush=True)
                return
            if args.stage == 'vlm_grpo':
                if args.reward_lab:
                    assert [t['id'] for t in first['config']['grpo_reward_recipe']['terms']] == ['contains', 'regex', 'repetition']
                stats = json.loads((root / '.runs' / run_id / 'metrics.json').read_text())
                if args.auto_scoring and REGISTRY[args.algorithm].mode=='rollout':
                    assert 1<=stats['policy_autotune']['limit']<=4
                    print('PASS auto scoring',stats['policy_autotune'],flush=True)
                if mode == 'rollout' and os.getenv('MAH_POLICY_INSPECTOR') != '0':
                    trace=client.get(f'/api/training/runs/{run_id}/policy-steps').json()['snapshot']
                    assert trace['step']==stats['current_step'] and trace['rows'] and trace['tokens']>0
                    assert trace['algorithm']==args.algorithm and 'pixel_values' not in json.dumps(trace)
                    print('PASS VLM policy inspector', flush=True)
                if args.holdout:
                    report = stats['policy_stats']
                    assert [entry['step'] for entry in report['history']] == [0, 1, 2]
                    assert all(entry['count'] == 1 for entry in report['history'])
                    assert first['config']['seed'] == args.seed
                    assert all(entry['tasks'][0]['name'] == 'color' for entry in report['history'])
                    assert report['groups'] == stats['generated_groups']
                    if args.agent:
                        assert set(report['curriculum']) == {'color-a','color-b'}
                        assert sum(x['groups'] for x in report['curriculum'].values()) == report['groups']
                    if args.verify_controls:
                        assert stats['stop_reason'] == 'early_stopping'
                        assert report['tokens'] <= report['budget'] == 2048
                        assert list(Path(report['best_path']).glob('*.safetensors'))
                        if settings.get('grpo_reward_recipe'):
                            assert all(t['n'] == report['responses'] for t in report['train_terms'].values())
                            assert all(t['n'] == 1 for t in report['eval_terms'].values())
                    print('PASS holdout', report, flush=True)
                if args.algorithm == 'ngu':
                    print('NGU', stats['ngu'], flush=True)
                    assert stats['ngu']['trainable'] >= 2
                assert any(value > 0 for value in stats['grad_norm_history']), f"GRPO produced no policy gradient: {stats.get('sample_outputs')}"
                if mode == 'rollout':
                    assert any(value > 0 for value in stats['reward_std_history']), f"All group rewards are equal; no reward-driven learning signal: {stats.get('sample_outputs')}"
                profile = stats['training_profile']
                assert profile['steps'] > 0
                if mode in ('rollout', 'online'):
                    assert profile['mean']['tokens_per_second'] > 0
                else:
                    assert profile['mean']['tokens_per_second'] is None
                assert all(profile['mean']['phases_ms'][key] > 0 for key in ('score', 'gradients', 'optimizer')), profile
                assert stats['native_algorithm'] == args.algorithm, stats
                assert stats['rl_engine'] == 'homellm_native', stats
                factory = REGISTRY[args.algorithm].loss_factory
                module = factory.__module__ if factory else 'homellm.training.rl.loss'
                assert stats['native_loss_class'].startswith(module + '.'), stats
                if mode == 'rollout':
                    assert stats['reward_history'] and stats['kl_history'], stats
                elif mode != 'teacher':
                    assert stats['preference_gap_history']
                if args.algorithm == 'sdpo':
                    assert stats['sdpo_teacher_forwards'] > 0 and any(value > 0 for value in stats['sdpo_distill_history']), stats
                print(f"PASS policy gradient, {args.algorithm}, gradient norm={stats['grad_norm_history']}", flush=True)
            print(f'PASS {args.stage}/{args.method}: real VLM finite loss, relative image paths, step 2', flush=True)
            response = client.post(f'/api/training/runs/{run_id}/continue', json={'max_steps': 4})
            assert response.status_code == 200, response.text
            result = completed(response.json()['run_id'])
            assert result['current_step'] == 4, result
            print('PASS VLM optimizer/checkpoint resume 2 -> 4', flush=True)
            final = Path(result['config']['output_dir']) / 'final_model'
            from safetensors.torch import load_file
            if args.method == 'full':
                before, after = load_file(str(base / 'model.safetensors')), load_file(str(final / 'model.safetensors'))
                language_keys = [key for key in before if not any(part in key for part in ('vision_tower', 'visual', 'multi_modal_projector'))]
                assert language_keys and any(not torch.equal(before[key], after[key]) for key in language_keys), 'Language weights did not change'
                if args.stage == 'vlm_pretrain':
                    assert all(torch.equal(before[key], after[key]) for key in before if 'vision_tower' in key), 'Frozen vision weights changed'
            else:
                weights = load_file(str(final / 'adapter_model.safetensors'))
                assert any(value.count_nonzero() for key, value in weights.items() if 'lora_B' in key), 'LoRA did not learn'
            print('PASS trainable weights changed; freeze policy preserved', flush=True)
            if args.verify_resume:
                assert args.stage == 'vlm_grpo'
                baseline_request = client.post('/api/vlm/start', json={**settings, 'max_steps': 4})
                assert baseline_request.status_code == 200, baseline_request.text
                baseline = completed(baseline_request.json()['run_id'])
                checkpoint = Path(baseline['config']['output_dir']) / 'checkpoint-2'
                replay_request = client.post('/api/vlm/start', json={**settings, 'max_steps': 4,
                    'resume_from_checkpoint': str(checkpoint)})
                assert replay_request.status_code == 200, replay_request.text
                replay = completed(replay_request.json()['run_id'])
                filename = 'model.safetensors' if args.method == 'full' else 'adapter_model.safetensors'
                baseline_weights = load_file(str(Path(baseline['config']['output_dir']) / 'final_model' / filename))
                replay_weights = load_file(str(Path(replay['config']['output_dir']) / 'final_model' / filename))
                assert baseline_weights.keys() == replay_weights.keys()
                assert all(torch.equal(baseline_weights[key], replay_weights[key]) for key in baseline_weights), 'Native optimizer/RNG/data resume diverged from uninterrupted run'
                print('PASS native uninterrupted/resumed weights are bitwise identical', flush=True)
            response = client.post('/api/vlm/load', json={'model_path': str(final)})
            assert response.status_code == 200, response.text
            response = client.post('/api/vlm/generate', json={'prompt': 'what color ?', 'image_base64':
                base64.b64encode((dataset / 'red.png').read_bytes()).decode(), 'max_tokens': 2, 'temperature': 0})
            assert response.status_code == 200 and isinstance(response.json()['text'], str), response.text
            print('PASS exported VLM/adapter reload and image inference', flush=True)
            if args.result:
                Path(args.result).write_text(json.dumps({'family': args.family, 'method': args.method,
                    'backend': args.backend, 'stage': args.stage, 'algorithm': args.algorithm,
                    'pretrained': args.model_path, 'weights_changed': True, 'resume_step': 4, 'exact_replay_verified': args.verify_resume,
                    'image_inference': response.json()['text'],
                    'metrics': json.loads((root / '.runs' / run_id / 'metrics.json').read_text())}, indent=2))
        finally:
            processes.shutdown()
            vlm.unload_vlm()


if __name__ == '__main__':
    main()
