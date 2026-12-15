"""One prompt per microbatch, with both responses scored in one forward."""

from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

from .policy import scoring_inputs


class PreferenceUpdate:
    def _offline_example(self, inputs, answers, tokenizer, index):
        from backend.services.posttraining.preferences import answer_tokens

        tokens = answer_tokens(tokenizer, answers)
        capacity = getattr(self.model.config, 'max_position_embeddings', None) or getattr(
            self.model.config, 'n_positions', None
        )
        limit = self.config['seq_len']
        if isinstance(capacity, int):
            limit = min(limit, capacity)
        if inputs['input_ids'].size(1) + max(map(len, tokens)) > limit:
            raise ValueError(
                f'Prompt and response exceed context length {limit} at example {self.cursor}'
            )
        return self._store_pair(
            inputs, [self.torch.tensor(ids) for ids in tokens], index
        )

    def _store_pair(self, inputs, actions, key=None):
        # Keep retries independent of generation and avoid retaining image tensors on GPU.
        self.pairs.append(({k: v.cpu() for k, v in inputs.items()}, [a.cpu() for a in actions], key))
        return True, None

    def _pair_reference(self, key, inputs, width):
        # Only immutable text rows with a fixed order can reuse reference scores.
        # Images can change on disk and online generations change every step.
        if key is None or self.config['stage'] != 'grpo':
            return self._reference_log_probs(inputs, width)
        cache = self.reference_cache
        if key in cache:
            cache.move_to_end(key)
            return cache[key].to(self.model.device)
        ref = self._reference_log_probs(inputs, width)
        if width <= 2048:
            if len(cache) >= 2048:
                cache.popitem(last=False)
            cache[key] = ref.cpu()
        return ref

    def _preference_step(self):
        torch = self.torch
        device = self.model.device
        total = []
        for prompt, actions, key in self.pairs:
            self.profile.phase('score')
            lengths = torch.tensor([len(row) for row in actions], device=device)
            padded = torch.nn.utils.rnn.pad_sequence(actions, batch_first=True).to(device)
            width = padded.shape[1]
            mask = torch.arange(width, device=device)[None, :] < lengths[:, None]
            inputs = scoring_inputs({k: v.to(device) for k, v in prompt.items()}, padded.unbind())
            inputs['attention_mask'][:, -width:] = mask
            ref = self._pair_reference(key, inputs, width) if self.objective.needs_reference else None
            self.profile.phase('gradients')
            logps = self._log_probs(self.model, inputs, width)
            batch = SimpleNamespace(action_mask=mask, log_probs_ref=ref)
            loss, stats = self.loss_fn(logps, batch)
            self.scaler.scale(loss / len(self.pairs)).backward()
            total.append(torch.stack([loss.detach(), *stats.values()]))
        means = torch.stack(total).mean(0)
        if not torch.isfinite(means).all():
            raise ValueError('Nonfinite preference training metrics')
        norm = self._optimizer_step()
        if norm is None:
            return None
        loss, *values = means.tolist()
        return loss, norm, dict(zip(stats, values, strict=True))

    def _train_preferences(self):
        from homellm.training.vlm_common import mark_training_completed

        self.reference_cache = OrderedDict()
        config = self.config
        text = config['stage'] == 'grpo'
        online = self.objective.mode == 'online'
        batch = config['grpo_train_batch_size' if text else 'batch_size']
        required = batch * config['gradient_accumulation']
        target = config['max_steps']
        self.metrics.update(status='training', total_steps=target, current_step=self.step)
        if online:
            self._evaluate(force=True)
        while self.step < target:
            self.profile.phase('prepare')
            self.pairs = []
            for _ in range(required * (1 + self.rl.max_refill_rounds)):
                if online and self._budget_empty():
                    break
                if online and text and self.cursor >= config['grpo_max_prompts']:
                    break
                self._collect()
                self.profile.phase('prepare')
                if len(self.pairs) == required:
                    break
            if not self.pairs:
                if online and self._stop_for_budget():
                    break
                if online and text and self.cursor >= config['grpo_max_prompts'] and self.step:
                    self.metrics.update(stop_reason='max_prompts')
                    break
                raise ValueError('No preference pairs. Check reward variation and the prompt budget.')
            loss, norm, stats = self._update()
            self.step += 1
            self.metrics.metrics['training_profile'] = self.profile.finish(self.scoring_limit)
            self.metrics.log_step(self.step, loss, self.optimizer.param_groups[0]['lr'])
            for key, value in {'grad_norm': norm, **stats}.items():
                self.metrics.metrics.setdefault(key + '_history', []).append(value)
            self.metrics.update(
                grad_norm=norm,
                data_cursor=self.cursor,
                optimizer_step=self.step,
                training_examples=len(self.pairs),
                filtered_groups=self.filtered,
                generated_groups=self.generated,
                **stats,
            )
            self.pairs.clear()
            exhausted = online and self._budget_empty()
            stop = online and self._evaluate(force=self.step == target or exhausted)
            if exhausted and not stop and self.step < target:
                stop = self._stop_for_budget()
            if stop or self.step % config['save_every'] == 0:
                self._save(Path(config['output_dir']) / f'checkpoint-{self.step}', state=True)
            if stop:
                break
        if online:
            self._evaluate(force=True)
        final = Path(config['output_dir']) / 'final_model'
        self._save(final, state=False)
        mark_training_completed(self.metrics, str(final))
