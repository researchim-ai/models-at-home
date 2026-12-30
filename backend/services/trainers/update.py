"""One optimizer update over a rollout buffer. Subclasses supply the model and teacher."""

from contextlib import nullcontext
from functools import cached_property

from .policy import scoring_batches, scoring_inputs, selected_log_probs, sequence_inputs
from .evaluation import PolicyEvaluation
from .preference import PreferenceUpdate
from .profile import TrainingProfile
from . import inspector


def reduction_weights(items, token_level):
    """Match the full-batch reduction when processing one sequence per forward."""
    if not items:
        raise ValueError('Cannot update an empty rollout buffer')
    if not token_level:
        return [1.0 / len(items)] * len(items)
    counts = [float(item.action_mask.sum()) for item in items]
    total = sum(counts)
    if not total:
        raise ValueError('No valid tokens in rollout buffer')
    return [count / total for count in counts]


class PolicyUpdate(PreferenceUpdate, PolicyEvaluation):
    @cached_property
    def policy_stats(self):
        return {}

    def _sampling_options(self, validation):
        if validation is not None:
            return dict(do_sample=False, num_beams=1, num_return_sequences=1,
                        temperature=None, top_p=None, top_k=None)
        return dict(do_sample=True, temperature=self.rl.temperature, top_p=1.0,
                    top_k=0, num_return_sequences=self.rl.group_size)

    @cached_property
    def profile(self):
        return TrainingProfile(getattr(getattr(self, 'model', None), 'device', 'cpu'))

    def _amp(self):
        dtype = self.torch.bfloat16 if self.config['mixed_precision'] == 'bf16' else self.torch.float16
        return (
            self.torch.autocast('cuda', dtype=dtype)
            if self.config['mixed_precision'] != 'no'
            else nullcontext()
        )

    def _log_probs(self, model, inputs, length):
        with self._amp():
            return selected_log_probs(model, inputs, length)

    def _reference_log_probs(self, inputs, length):
        if self.rl.kl_weight <= 0 and not self.objective.needs_reference:
            return None
        with self.torch.no_grad():
            if self.reference is not None:
                return self._log_probs(self.reference, inputs, length).detach()
            with self.model.disable_adapter():
                return self._log_probs(self.model, inputs, length).detach()

    @cached_property
    def ngu_queue(self):
        from backend.services.posttraining.algorithms.ngu import RetryQueue
        return RetryQueue()

    @cached_property
    def curriculum(self):
        from .curriculum import Curriculum
        return Curriculum(self.data, getattr(self, 'order', range(len(self.data))), self.policy_stats)

    def _next_index(self, order=None):
        job = getattr(self, 'ngu_job', None)
        if job is not None:
            return job.index
        if getattr(self, 'config', {}).get('policy_curriculum'):
            index = self.curriculum.next(self.cursor)
            self.cursor += 1
            return index
        pos = self.cursor % len(self.data)
        self.cursor += 1
        return order[pos] if order is not None else pos

    def _generation_limit(self):
        job = getattr(self, 'ngu_job', None)
        limit = self.rl.max_new_tokens
        if getattr(self, '_in_validation', False):
            return limit
        budget = self.config.get('policy_token_budget', 0)
        if budget:
            limit = min(limit, (budget - self.policy_stats.get('tokens', 0)) // self.rl.group_size)
        if job is not None:
            limit = min(limit, (self.config['ngu_token_budget'] - job.tokens) // self.rl.group_size)
        return limit

    def _record_group(self, inputs, completions, texts, rewards, *, index, prompt, refs=None):
        """Apply group scoring and store only trainable rollouts, for text and vision alike."""
        from homellm.training.rl.loss import compute_overlong_penalty

        torch = self.torch
        if rewards.shape != (len(completions),) or len(texts) != len(completions):
            raise ValueError('Expected one scalar reward per completion')
        self.profile.generated += sum(getattr(self, 'turn_lengths', None) or map(len, completions))
        if self.rl.algorithm.value == 'dapo':
            lengths = torch.tensor([len(c) for c in completions], device=rewards.device)
            rewards = rewards + compute_overlong_penalty(
                lengths, self.rl.max_new_tokens, self.rl.overlong_buffer, self.rl.overlong_penalty
            )

        scores = rewards.detach().cpu()
        if not torch.isfinite(scores).all():
            raise ValueError('Reward is not finite')
        if getattr(self, 'config', {}).get('stage') in ('grpo', 'vlm_grpo'):
            self._record_cost(scores, completions)
        if getattr(self, 'config', {}).get('policy_curriculum'):
            self.curriculum.observe(index, scores.tolist(), self.config['policy_eval_threshold'])
        pairs = list(zip(scores.tolist(), texts, strict=True))
        label = 'VLM native rollout' if refs is not None else prompt[-1]['content']
        for reward, text in pairs:
            self.metrics.log_sample_output(label, text, reward)

        # A filtered SDPO group can still provide a teacher for a later attempt.
        if self.rl.algorithm.value == 'sdpo':
            best, solution = max(pairs, key=lambda pair: pair[0])
            if best >= self.rl.sdpo_success_threshold:
                self.successful[index] = solution

        uid = self.generated
        self.generated += 1
        if getattr(self, 'ngu_job', None) is not None:
            return self.ngu_queue.record(self, inputs, completions, texts, scores, uid, prompt, refs)
        if getattr(getattr(self, 'objective', None), 'mode', None) == 'online':
            if scores.max() == scores.min():
                self.filtered += 1
                return False, scores
            self._store_pair(
                inputs, [completions[int(scores.argmax())], completions[int(scores.argmin())]]
            )
            return True, scores
        if self.rl.dynamic_sampling and scores.max() == scores.min():
            # Same criterion as ReplayBuffer.append_group, before policy/reference forwards.
            self.filtered += 1
            return False, scores

        advantages = self.objective.advantages(rewards, self.rl).cpu()
        self.profile.phase('score')
        with torch.no_grad():
            items = self._score_group(inputs, completions, texts, scores, advantages, uid)
        self.buffer.append_group(items, uid)
        self.sidecars[uid] = {
            'inputs': {key: value.cpu() for key, value in inputs.items()},
            'index': index,
            'prompt': prompt,
            **({'refs': refs} if refs is not None else {'reward_std': float(scores.std())}),
        }
        return True, scores

    @property
    def scoring_limit(self):
        return getattr(self, '_scoring_limit', self.config.get('grpo_scoring_batch_size', 1))

    def _scoring_state(self):
        return {
            key: getattr(self, key)
            for key in ('_bytes_per_token', '_auto_ceiling', '_auto_retries')
            if hasattr(self, key)
        }

    def _restore_scoring(self, state):
        if self.config.get('policy_deterministic'):
            # Ignore a dynamic width recorded by older versions of the trainer.
            self._scoring_limit = self.config.get('grpo_scoring_batch_size', 1)
            return
        self._scoring_limit = state.get('scoring_limit', self.scoring_limit)
        if self.config.get('policy_auto_scoring'):
            for key in ('_bytes_per_token', '_auto_ceiling', '_auto_retries'):
                if key in state.get('scoring_state', {}):
                    setattr(self, key, state['scoring_state'][key])

    @staticmethod
    def _safe_width(free, total, bytes_per_token, tokens, previous, ceiling):
        # Keep at least 1 GiB or 15% for other allocations. Grow at most 2x.
        available = max(0, free - max(1024**3, total * 15 // 100))
        if not bytes_per_token:
            return 1
        return max(1, min(ceiling, previous * 2, available // (bytes_per_token * tokens)))

    def _score_group(self, inputs, completions, texts, scores, advantages, uid):
        """Score frozen policy and reference in bounded batches, preserving sample order."""
        from homellm.training.rl.experience import Experience

        torch = self.torch
        prompt_length = inputs['input_ids'].size(1)
        items = [None] * len(completions)
        limit = self.scoring_limit
        device = inputs['input_ids'].device
        # Changing the scoring batch changes reduction order even with deterministic kernels.
        strict = self.config.get('policy_deterministic', False)
        auto = not strict and self.config.get('policy_auto_scoring') and device.type == 'cuda'
        frames = getattr(self, 'turn_frames', None)
        width = 1 if frames else (4 if auto else limit)
        for indices in scoring_batches(inputs, completions, width):
            while indices:
                if auto:
                    free, total = torch.cuda.mem_get_info(device)
                    tokens = prompt_length + len(completions[indices[0]])
                    limit = self._safe_width(
                        free,
                        total,
                        getattr(self, '_bytes_per_token', 0),
                        tokens,
                        limit,
                        getattr(self, '_auto_ceiling', 4),
                    )
                    before = torch.cuda.memory_stats(device)['allocated_bytes.all.allocated']
                chunk = indices[:limit]
                length = len(completions[chunk[0]])
                try:
                    actions = [completions[i] for i in chunk]
                    if frames:
                        sequences, old, ref = self._score_batch(inputs, actions, frames[chunk[0]])
                    else:
                        sequences, old, ref = self._score_batch(inputs, actions)
                except torch.cuda.OutOfMemoryError:
                    if strict or len(chunk) == 1:
                        raise
                    # Retry only this chunk after the failed call's tensors are released.
                    limit = self._scoring_limit = len(chunk) // 2
                    if auto:
                        self._auto_ceiling = limit
                        self._auto_retries = getattr(self, '_auto_retries', 0) + 1
                    continue
                if auto:
                    # Cumulative bytes allocated during the pass bound transient activation use.
                    delta = torch.cuda.memory_stats(device)['allocated_bytes.all.allocated'] - before
                    self._bytes_per_token = max(
                        getattr(self, '_bytes_per_token', 0), delta // (tokens * len(chunk)), 1
                    )
                    self._scoring_limit = limit
                    self.metrics.metrics['policy_autotune'] = dict(
                        limit=limit,
                        last_batch=len(chunk),
                        free_mib=free // 2**20,
                        retries=getattr(self, '_auto_retries', 0),
                    )
                for row, i in enumerate(chunk):
                    items[i] = Experience(
                        sequences=sequences[row],
                        prompt_length=prompt_length,
                        action_log_probs=old[row],
                        log_probs_ref=ref[row] if ref is not None else None,
                        returns=scores[i].view(1),
                        advantages=advantages[i].view(1),
                        action_mask=(
                            self.turn_masks[i]
                            if getattr(self, 'turn_masks', None)
                            else torch.ones(length)
                        ),
                        attention_mask=torch.ones(prompt_length + length),
                        prompt_id=uid,
                        completion_text=texts[i],
                    )
                indices = indices[len(chunk) :]
        if frames:
            for item, history in zip(items, frames, strict=True):
                item.vision_frames = history
        if inspector.enabled(self):
            inspector.group_info(
                items,
                scores,
                getattr(self, '_sampler_version', self.step),
                getattr(self, '_sampler_logps', None),
            )
            if getattr(self, 'turn_calls', None):
                for item, calls in zip(items, self.turn_calls, strict=True):
                    item.rollout_info['calls'] = calls[:8]
                    item.rollout_info['more_calls'] = len(calls) > 8
        if (
            self.config.get('policy_rollout_gpu') is not None
            and self.config.get('policy_rollout_mode', 'sync') != 'sync'
        ):
            from .prefetch import correct_rollouts

            correct_rollouts(self, items)
        return items

    def _score_batch(self, inputs, actions, frames=None):
        full = scoring_inputs(inputs, actions)
        if frames:
            from .frames import with_frames
            full = with_frames(full, frames)
        length = len(actions[0])
        old = self._log_probs(self.model, full, length)
        ref = self._reference_log_probs(full, length)
        return full['input_ids'].cpu(), old.cpu(), ref.cpu() if ref is not None else None

    def _update(self):
        # An FP16 overflow is a scaler adjustment, not an optimizer update.
        # Retry the same experiences; never consume another rollout or advance LR.
        for _ in range(17):
            result = self._update_once()
            if result is not None:
                return result
            self.amp_overflow_retries = getattr(self, 'amp_overflow_retries', 0) + 1
            self.metrics.update(
                amp_overflow_retries=self.amp_overflow_retries, grad_scaler_scale=self.scaler.get_scale()
            )
        raise ValueError(
            'FP16 policy gradients remain nonfinite after scaler retries; use BF16 or Float32'
        )

    def _update_once(self):
        torch = self.torch
        self.profile.phase('gradients')
        self._training_mode()
        self.optimizer.zero_grad(set_to_none=True)
        if self.objective.mode != 'rollout':
            return self._preference_step()
        items = self.buffer.items
        weights = reduction_weights(items, self.rl.token_level_loss)
        compact = self.objective.loss_factory is None and getattr(
            self.loss_fn, 'supports_compact_metrics', False
        )
        options = {'compact_metrics': True} if compact else {}
        trace = inspector.Inspector(self) if inspector.enabled(self) else None
        losses, kls, distills = [], [], []
        # Cache only the current prompt; multiple images from different groups
        # must not accumulate on the accelerator.
        cached_uid = None
        prompt_inputs = None
        for experience, weight in zip(items, weights, strict=True):
            if prompt_inputs is None or cached_uid != experience.prompt_id:
                cached_uid = experience.prompt_id
                sidecar = self.sidecars[cached_uid]
                prompt_inputs = {
                    key: value.to(self.model.device) for key, value in sidecar['inputs'].items()
                }
            batch = experience.to(self.model.device)
            sequence = batch.sequences.unsqueeze(0)
            completion = sequence[:, experience.prompt_length :]
            inputs = sequence_inputs(prompt_inputs, sequence)
            if getattr(experience, 'vision_frames', None):
                from .frames import with_frames
                inputs = with_frames(inputs, experience.vision_frames)
            # Every model forward, including teacher/reference, carries the vision tensors.
            batch.action_log_probs = batch.action_log_probs.unsqueeze(0)
            batch.log_probs_ref = (
                batch.log_probs_ref.unsqueeze(0) if batch.log_probs_ref is not None else None
            )
            batch.advantages = batch.advantages.view(1, 1)
            batch.action_mask = batch.action_mask.unsqueeze(0)
            teacher = (
                self._teacher(experience, completion) if self.rl.algorithm.value == 'sdpo' else None
            )
            logps = self._log_probs(self.model, inputs, completion.shape[1])
            if self.rl.algorithm.value == 'sdpo':
                loss, values = self.loss_fn(
                    logps,
                    batch,
                    teacher_log_probs=teacher,
                    distillation_mask=torch.ones(1, device=self.model.device)
                    if teacher is not None
                    else None,
                    **options,
                )
            else:
                loss, values = self.loss_fn(logps, batch, **options)
            if not torch.isfinite(loss):
                raise ValueError('Native policy loss is not finite')
            self.scaler.scale(loss * weight).backward()
            if trace is not None:
                try:
                    trace.observe(experience, batch, logps, loss, weight, sidecar)
                except (RuntimeError, ValueError, TypeError, KeyError, AttributeError) as error:
                    inspector.disable(self, error)
                    trace = None
            losses.append(loss.detach() * weight)
            kls.append(values.get('kl_mean', 0) * weight)
            distills.append(values.get('sdpo_distill_loss', 0) * weight)
        norm = self._optimizer_step()
        if norm is None:
            return None
        if trace is not None:
            try:
                trace.save(self)
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                inspector.disable(self, error)
        return float(sum(losses)), float(sum(kls)), float(norm), float(sum(distills))

    def _optimizer_step(self):
        torch = self.torch
        self.profile.phase('optimizer')
        self.scaler.unscale_(self.optimizer)
        if getattr(self, 'replicas', None) is not None:
            self.replicas.reduce(self)
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            float(self.config.get('max_grad_norm', 1.0)) or float('inf'),
        )
        if not torch.isfinite(norm):
            if self.scaler.is_enabled():
                self.scaler.update(new_scale=max(self.scaler.get_scale() / 2, 1e-8))
                self.optimizer.zero_grad(set_to_none=True)
                return None
            raise ValueError('Native policy gradient is not finite')
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        return float(norm)
