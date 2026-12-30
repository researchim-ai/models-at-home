"""Single-GPU VLM transport/training loop over homellm's own RL core.

Objective, advantages, replay filtering, overlong shaping and SDPO distillation
are imported from homellm.training.rl, never reimplemented through TRL.
"""

import hashlib
import json
import random
from pathlib import Path

from backend.services.trainers.update import PolicyUpdate


class NativeVLMTrainer(PolicyUpdate):
    def __init__(self, config, metrics):
        import torch
        from homellm.training import vlm_common as common
        from homellm.training.rl.experience import ReplayBuffer

        from backend.services.posttraining import objective

        self.objective = objective(config['grpo_algorithm'])
        from backend.services.trainers.policy import native_config
        from backend.services.vlm_runtime import (
            apply_adapters,
            load_model,
            runtime_types,
        )

        self.config, self.metrics, self.torch = config, metrics, torch
        from backend.services.rewards.vision import reward_function

        self.reward = (
            reward_function(
                config['grpo_reward_fn'],
                secondary=config.get('grpo_secondary_reward'),
                recipe=config.get('grpo_reward_recipe'),
                observe=self._observe_reward,
            )
            if self.objective.mode in ('rollout', 'online')
            else None
        )
        self.rl = native_config(config)
        if not torch.cuda.is_available():
            raise ValueError('Native VLM GRPO requires CUDA in the selected ML runtime')
        import numpy as np
        seed = int(config.get('seed', 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        metrics.update(
            status='loading_model',
            stage='vlm_grpo',
            rl_engine='homellm_native',
            native_algorithm=self.objective.id,
        )
        self.processor = common.load_vlm_processor(config['base_model_path'], config)
        self.model = apply_adapters(load_model(config['base_model_path'], config, 'cuda'), config)
        if config.get('initial_adapter') and not config.get('resume_from_checkpoint'):
            from backend.services.native_checkpoints import initialize_adapter
            initialize_adapter(self.model, config['initial_adapter'])
        if config['mixed_precision'] == 'fp16':
            # GradScaler needs fp32 master gradients; autocast still runs fp16.
            for parameter in self.model.parameters():
                if parameter.requires_grad:
                    parameter.data = parameter.data.float()
        # Policy ratios compare eval rollouts and training forwards: disable dropout.
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        self.reference = None
        needs_ref = self.objective.needs_reference or (
            self.objective.mode == 'rollout' and self.rl.kl_weight > 0
        )
        if needs_ref and (
            config['tuning_method'] == 'full' or not hasattr(self.model, 'disable_adapter')
        ):
            self.reference = load_model(
                config['base_model_path'], {**config, 'tuning_method': 'full'}, 'cuda'
            )
            self.reference.requires_grad_(False).eval()
        self.loss_fn = self.objective.loss(self.model, self.rl)
        self.buffer = ReplayBuffer()
        self.data = runtime_types(config)[0](
            config['data_path'], field_map=config.get('vlm_columns') or None
        )
        if not len(self.data):
            raise ValueError('GRPO dataset contains no valid examples')
        self.cursor = self.step = self.filtered = self.generated = self.teacher_forwards = 0
        self.successful = {}
        self.sidecars = {}
        from backend.services.peft_methods import groups
        self.optimizer = torch.optim.AdamW(
            groups(self.model, config), lr=config['learning_rate']
        )
        from transformers import get_scheduler

        self.scheduler = get_scheduler(
            config['lr_schedule'],
            self.optimizer,
            num_warmup_steps=config['warmup_steps'],
            num_training_steps=config['max_steps'],
        )
        self.scaler = torch.amp.GradScaler('cuda', enabled=config['mixed_precision'] == 'fp16')
        self.signature = self._signature()
        self._restore()
        if config.get('policy_curriculum'):
            # Validate labels before any validation or rollout and reuse restored counters.
            _ = self.curriculum
        self._training_mode()
        metrics.update(
            native_loss_class=type(self.loss_fn).__module__ + '.' + type(self.loss_fn).__name__,
            trainable_params=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
        )

    def _signature(self):
        keys = (
            'base_model_path',
            'tuning_method',
            'training_backend',
            'lora_r',
            'lora_alpha',
            'lora_target_modules',
            'grpo_algorithm',
            'grpo_group_size',
            'grpo_temperature',
            'grpo_max_new_tokens',
            'grpo_reward_fn',
            'grpo_clip_eps_low',
            'grpo_clip_eps_high',
            'grpo_kl_weight',
            'seq_len',
            'min_pixels',
            'max_pixels',
            'batch_size',
            'gradient_accumulation',
            'sdpo_success_threshold',
            'sdpo_alpha',
            'sdpo_loss_weight',
            'grpo_overlong_buffer',
            'grpo_overlong_penalty',
            'grpo_max_refill_rounds',
            'data_base_dir',
            'mixed_precision',
            'learning_rate',
            'warmup_steps',
            'lr_schedule',
            'freeze_vision_tower',
            'freeze_projector',
            'freeze_language_model',
            'lora_dropout',
            'lora_modules_to_save',
            'gradient_checkpointing',
        )
        payload = {key: self.config.get(key) for key in keys}
        if self.config.get('peft_variant'):
            payload['peft_variant'] = self.config['peft_variant']
            if self.config['peft_variant']=='loraplus':
                payload['loraplus_ratio'] = self.config['loraplus_ratio']
        if self.config.get('enable_thinking') is not None:
            payload['enable_thinking'] = self.config['enable_thinking']
        if self.config.get('deterministic_training'):
            payload['deterministic_training'] = True
        # Preserve signatures of checkpoints created with the old fixed seed.
        if self.config.get('seed', 42) != 42:
            payload['seed'] = self.config['seed']
        if self.config.get('grpo_algorithm') == 'ngu':
            payload.update({k: v for k, v in self.config.items() if k.startswith('ngu_')})
        for key in ('preference_beta', 'preference_margin'):
            if self.config.get(key) is not None:
                payload[key] = self.config[key]
        if self.config.get('policy_turns', 1) > 1:
            payload['policy_turns'] = self.config['policy_turns']
        if self.config.get('policy_curriculum'):
            payload['policy_curriculum'] = True
        if self.config.get('policy_auto_scoring'):
            payload['policy_auto_scoring'] = True
        if self.config.get('grpo_scoring_batch_size', 1) != 1:
            payload['grpo_scoring_batch_size'] = self.config['grpo_scoring_batch_size']
        for key in (
            'grpo_temperature',
            'grpo_clip_eps_low',
            'grpo_clip_eps_high',
            'grpo_kl_weight',
            'sdpo_success_threshold',
            'sdpo_alpha',
            'sdpo_loss_weight',
            'grpo_overlong_penalty',
            'learning_rate',
            'lora_dropout',
        ):
            if payload[key] is not None:
                payload[key] = float(payload[key])
        from backend.services.rewards.registry import fingerprint

        from backend.services.trainers.evaluation import evaluation_signature
        evaluation_signature(self.config, payload)
        fingerprint(self.config, payload)
        policy = getattr(self, 'objective', None)
        if policy and policy.native_only:
            payload['objective_version'] = policy.version
        digest = hashlib.sha256()
        with Path(self.config['data_path']).open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        payload['dataset_sha256'] = digest.hexdigest()
        model_config = Path(self.config.get('base_model_path') or '') / 'config.json'
        if model_config.is_file():
            payload['model_config_sha256'] = hashlib.sha256(model_config.read_bytes()).hexdigest()
        self.signature_payload = payload
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _training_mode(self):
        if self.config['training_backend'] == 'unsloth':
            from unsloth import FastVisionModel

            FastVisionModel.for_training(
                self.model, use_gradient_checkpointing=self.config['gradient_checkpointing']
            )
        elif self.config['gradient_checkpointing']:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False}
            )
        self.model.train()
        self.model.config.use_cache = False

    def _encode(self, messages, images):
        from backend.services.vlm_runtime import generation_prompt
        text = generation_prompt(self.processor, messages, self.config)
        result = self.processor(
            text=[text], images=[images], return_tensors='pt', return_token_type_ids=False
        )
        if (
            self.objective.mode in ('rollout', 'online')
            and result['input_ids'].shape[1] + self.rl.max_new_tokens > self.config['seq_len']
        ):
            raise ValueError(
                'Expanded image prompt + completion budget exceeds seq_len; image tokens cannot be truncated'
            )
        if self.objective.mode in ('pairs', 'teacher'):
            return result
        return result.to(self.model.device)

    def _collect(self, *, validation=None):
        from homellm.training.vlm_data import load_image

        from backend.services.datasets.vision import prompt_and_answer
        from backend.services.trainers.policy import split_completions

        torch = self.torch
        index = self._next_index() if validation is None else None
        example = self.data[index] if validation is None else validation
        prompt, answer = prompt_and_answer(example)
        turns = self.config.get('policy_turns', 1)
        if turns > 1:
            from backend.services.trainers.interaction import initial_messages, interact, interaction_rewards
            prompt = initial_messages(example, turns, prompt)
        images = [load_image(ref) for ref in example['image_refs']]
        if not images or any(image is None for image in images):
            raise ValueError('GRPO image could not be loaded')
        inputs = self._encode(prompt, images)
        if example.get('targets'):
            return self._offline_example(inputs, example['targets'], self.processor.tokenizer, index)
        prompt_length = inputs['input_ids'].shape[1]
        suppressed = sorted(
            {
                getattr(self.model.config, key)
                for key in (
                    'image_token_id',
                    'video_token_id',
                    'vision_start_token_id',
                    'vision_end_token_id',
                )
                if isinstance(getattr(self.model.config, key, None), int)
            }
        )
        self.model.eval()
        if self.config['training_backend'] == 'unsloth':
            from unsloth import FastVisionModel

            FastVisionModel.for_inference(self.model)
        if validation is None:
            self.profile.phase('generate')
        with torch.no_grad(), self._amp():
            sequences = self.model.generate(
                **inputs,
                max_new_tokens=self._generation_limit(),
                **self._sampling_options(validation),
                suppress_tokens=suppressed,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                use_cache=True,
            )
            completions = split_completions(
                sequences, prompt_length, self.model.generation_config.eos_token_id
            )
            visual = None
            if turns > 1:
                if example['metadata'].get('state_images'):
                    from backend.services.trainers.frames import VisualTurns
                    visual = VisualTurns(self, example['metadata']['state_images'], len(completions))
                texts, masks, lengths, traces = interact(
                    self, inputs, completions, example, validation,
                    tokenizer=self.processor.tokenizer, suppressed=suppressed, visual=visual,
                )
            else:
                masks = traces = None
                lengths = list(map(len, completions))
                texts = self.processor.batch_decode(completions, skip_special_tokens=True)
        if validation is None:
            self.profile.phase('reward')
            self._training_mode()
        self.model.eval()  # no checkpoint graph needed for frozen rollout probabilities
        scores = self.reward(texts, [answer] * len(texts))
        rewards = torch.tensor(scores, dtype=torch.float32, device=self.model.device)
        if traces is not None:
            rewards = interaction_rewards(self, example, texts, traces, rewards, validation)
        if validation is not None:
            return rewards.item(), lengths[0]
        self.turn_frames = visual.histories if visual is not None else None
        self.turn_masks, self.turn_lengths, self.turn_calls = masks, lengths, traces
        try:
            return self._record_group(
                inputs, completions, texts, rewards, index=index, prompt=prompt, refs=example['image_refs']
            )
        finally:
            self.turn_masks = self.turn_lengths = self.turn_calls = self.turn_frames = None

    def _teacher(self, experience, completion):
        from homellm.training.vlm_data import load_image

        from backend.services.trainers.policy import sequence_inputs, teacher_messages

        sidecar = self.sidecars[experience.prompt_id]
        solution = self.successful.get(sidecar['index'])
        if solution is None:
            return None
        images = [load_image(ref) for ref in sidecar['refs']]
        if any(image is None for image in images):
            raise ValueError('SDPO teacher image failed to load')
        inputs = self._encode(teacher_messages(sidecar['prompt'], solution), images)
        sequence = self.torch.cat([inputs['input_ids'], completion], dim=-1)
        self.teacher_forwards += 1
        with self.torch.no_grad():
            return self._log_probs(
                self.model, sequence_inputs(inputs, sequence), completion.shape[1]
            ).detach()

    def _save(self, directory, *, state, best=False):
        directory.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(directory)
        self.processor.save_pretrained(directory)
        if state:
            self.torch.save(
                {
                    'engine': 'homellm_native_v1',
                    'signature': self.signature,
                    'signature_payload': self.signature_payload,
                    'step': self.step,
                    'cursor': self.cursor,
                    'successful': self.successful,
                    'filtered': self.filtered,
                    'generated': self.generated,
                    'policy_stats': self.policy_stats,
                    **({'ngu_queue': self.ngu_queue} if self.objective.id == 'ngu' else {}),
                    'scoring_limit': self.scoring_limit,
                    'scoring_state': self._scoring_state(),
                    'teacher_forwards': self.teacher_forwards,
                    'optimizer': self.optimizer.state_dict(),
                    'scheduler': self.scheduler.state_dict(),
                    'scaler': self.scaler.state_dict(),
                    'python_rng': random.getstate(),
                    'torch_rng': self.torch.get_rng_state(),
                    'cuda_rng': self.torch.cuda.get_rng_state_all(),
                },
                directory / 'native_state.pt',
            )
            (directory / 'native_manifest.json').write_text(
                json.dumps(
                    {'engine': 'homellm_native_v1', 'step': self.step, 'signature': self.signature}
                )
            )
        if not best:
            self.metrics.log_checkpoint(str(directory), step=self.step)

    def _restore(self):
        checkpoint = self.config.get('resume_from_checkpoint')
        if not checkpoint:
            return
        checkpoint = Path(checkpoint)
        if not (checkpoint / 'native_state.pt').is_file():
            raise ValueError(
                'Checkpoint is not a native VLM GRPO optimizer checkpoint; TRL/legacy resume is incompatible'
            )
        state = self.torch.load(checkpoint / 'native_state.pt', map_location='cpu', weights_only=False)
        if state['engine'] != 'homellm_native_v1' or state['signature'] != self.signature:
            differences = {
                key: (value, self.signature_payload.get(key))
                for key, value in state.get('signature_payload', {}).items()
                if value != self.signature_payload.get(key)
            }
            raise ValueError(
                f'Native GRPO checkpoint model/data/objective settings differ from this run: {differences}'
            )
        if hasattr(self.model, 'peft_config'):
            from peft import set_peft_model_state_dict
            from peft.utils.save_and_load import load_peft_weights

            result = set_peft_model_state_dict(self.model, load_peft_weights(str(checkpoint)))
            missing = [key for key in result.missing_keys if 'lora_' in key or 'modules_to_save' in key]
            if result.unexpected_keys or missing:
                raise ValueError(f'Adapter checkpoint keys differ: missing={missing}, unexpected={result.unexpected_keys}')
        else:
            from safetensors.torch import load_file

            weights = {}
            for path in checkpoint.glob('*.safetensors'):
                weights.update(load_file(str(path)))
            from backend.services.native_checkpoints import load_full_state

            load_full_state(self.model, weights)
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        # The newly requested plan may extend the original scheduler horizon.
        if hasattr(self.scheduler, 'lr_lambdas'):
            for group, base, fn in zip(
                self.optimizer.param_groups, self.scheduler.base_lrs, self.scheduler.lr_lambdas
            ):
                group['lr'] = base * fn(state['step'])
        self.scaler.load_state_dict(state['scaler'])
        self.step, self.cursor = state['step'], state['cursor']
        if self.step >= self.config['max_steps']:
            raise ValueError('Checkpoint has reached max_steps; provide a larger native training plan')
        self.successful = state['successful']
        self.filtered, self.generated = state['filtered'], state['generated']
        self._restore_policy_stats(state)
        if self.objective.id == 'ngu':
            self.ngu_queue = state['ngu_queue']
        self._restore_scoring(state)
        self.teacher_forwards = state.get('teacher_forwards', 0)
        random.setstate(state['python_rng'])
        self.torch.set_rng_state(state['torch_rng'])
        self.torch.cuda.set_rng_state_all(state['cuda_rng'])

    def train(self):
        if self.objective.mode != 'rollout':
            return self._train_preferences()
        from homellm.training.vlm_common import mark_training_completed

        target = self.config['max_steps']
        self.metrics.update(status='training', total_steps=target, current_step=self.step)
        self._evaluate(force=True)
        while self.step < target:
            if self._stop_for_budget():
                break
            self.profile.phase('prepare')
            self.buffer.clear()
            self.sidecars.clear()
            rewards = []
            required = self.config['batch_size'] * self.config['gradient_accumulation']
            if self.objective.id == 'ngu':
                from backend.services.posttraining.algorithms.ngu import collect_batch
                rewards = collect_batch(self, required)
            else:
                groups = attempts = 0
                while groups < required and not self._budget_empty() and attempts < required * (1 + self.rl.max_refill_rounds):
                    added, values = self._collect()
                    self.profile.phase('prepare')
                    if added:
                        rewards.append(values)
                    groups += int(added)
                    attempts += 1
                if groups < required and not self._budget_empty():
                    raise ValueError(
                        'Native dynamic sampling exhausted refill rounds: insufficient nonconstant reward groups; revise reward or dataset'
                    )
            if not rewards and self._stop_for_budget():
                break
            loss, kl, norm, distill = self._update()
            self.metrics.metrics['training_profile'] = self.profile.finish(self.scoring_limit)
            self.step += 1
            all_rewards = self.torch.cat(rewards)
            std = float(self.torch.stack([group.std() for group in rewards]).mean())
            warning = (
                'Во всех группах одинаковые награды: сигнал от reward равен нулю.' if std == 0 else None
            )
            self.metrics.log_step(
                self.step, loss, self.optimizer.param_groups[0]['lr'], reward=float(all_rewards.mean())
            )
            for key, value in [
                ('grad_norm_history', norm),
                ('kl_history', kl),
                ('reward_std_history', std),
                ('sdpo_distill_history', distill),
            ]:
                self.metrics.metrics.setdefault(key, []).append(value)
            self.metrics.update(
                current_kl=kl,
                training_warning=warning,
                filtered_groups=self.filtered,
                generated_groups=self.generated,
                sdpo_teacher_forwards=self.teacher_forwards,
                optimizer_step=self.step,
                data_cursor=self.cursor,
            )
            exhausted = self._budget_empty()
            stop = self._evaluate(force=self.step == target or exhausted)
            if exhausted and not stop and self.step < target:
                stop = self._stop_for_budget()
            if stop or self.step % self.config['save_every'] == 0:
                self._save(Path(self.config['output_dir']) / f'checkpoint-{self.step}', state=True)
            if stop:
                break
        self._evaluate(force=True)
        final = Path(self.config['output_dir']) / 'final_model'
        self._save(final, state=False)
        mark_training_completed(self.metrics, str(final))
