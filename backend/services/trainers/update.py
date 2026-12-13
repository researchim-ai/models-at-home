"""One optimizer update over a rollout buffer. Subclasses supply the model and teacher."""
from contextlib import nullcontext

from .policy import selected_log_probs, sequence_inputs


class PolicyUpdate:
    def _amp(self):
        dtype = self.torch.bfloat16 if self.config['mixed_precision'] == 'bf16' else self.torch.float16
        return self.torch.autocast('cuda', dtype=dtype) if self.config['mixed_precision'] != 'no' else nullcontext()

    def _log_probs(self, model, inputs, length):
        with self._amp():
            return selected_log_probs(model, inputs, length)

    def _reference_log_probs(self, inputs, length):
        if self.rl.kl_weight <= 0:
            return None
        with self.torch.no_grad():
            if self.reference is not None:
                return self._log_probs(self.reference, inputs, length).detach()
            with self.model.disable_adapter():
                return self._log_probs(self.model, inputs, length).detach()

    def _update(self):
        # An FP16 overflow is a scaler adjustment, not an optimizer update.
        # Retry the same experiences; never consume another rollout or advance LR.
        for _ in range(17):
            result=self._update_once()
            if result is not None:return result
            self.amp_overflow_retries=getattr(self,'amp_overflow_retries',0)+1
            self.metrics.update(amp_overflow_retries=self.amp_overflow_retries,grad_scaler_scale=self.scaler.get_scale())
        raise ValueError('FP16 policy gradients remain nonfinite after scaler retries; use BF16 or Float32')

    def _update_once(self):
        torch = self.torch
        self._training_mode()
        self.optimizer.zero_grad(set_to_none=True)
        items = self.buffer.items
        token_count = sum(item.action_mask.sum().item() for item in items)
        losses, kls, distills = [], [], []
        for experience in items:
            sidecar = self.sidecars[experience.prompt_id]
            inputs = {key: value.to(self.model.device) for key, value in sidecar['inputs'].items()}
            sequence = experience.sequences.to(self.model.device).unsqueeze(0)
            completion = sequence[:, experience.prompt_length:]
            inputs = sequence_inputs(inputs, sequence)
            # Every model forward, including teacher/reference, carries the vision tensors.
            batch = experience.to(self.model.device)
            batch.action_log_probs = batch.action_log_probs.unsqueeze(0)
            batch.log_probs_ref = batch.log_probs_ref.unsqueeze(0) if batch.log_probs_ref is not None else None
            batch.advantages = batch.advantages.view(1, 1)
            batch.action_mask = batch.action_mask.unsqueeze(0)
            teacher = self._teacher(experience, completion) if self.rl.algorithm.value == 'sdpo' else None
            logps = self._log_probs(self.model, inputs, completion.shape[1])
            if self.rl.algorithm.value == 'sdpo':
                loss, values = self.loss_fn(logps, batch, teacher_log_probs=teacher,
                    distillation_mask=torch.ones(1, device=self.model.device) if teacher is not None else None)
            else:
                loss, values = self.loss_fn(logps, batch)
            # Exact native reduction over the entire accumulated update, including
            # variable-length completions (DAPO token-level vs sample-level GRPO).
            weight = completion.shape[1] / token_count if self.rl.token_level_loss else 1 / len(items)
            if not torch.isfinite(loss):
                raise ValueError('Native policy loss is not finite')
            self.scaler.scale(loss * weight).backward()
            losses.append(float(loss.detach()) * weight)
            kls.append(float(values.get('kl_mean', 0)) * weight)
            distills.append(float(values.get('sdpo_distill_loss', 0)) * weight)
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], float(self.config.get('max_grad_norm',1.0)) or float('inf'))
        if not torch.isfinite(norm):
            if self.scaler.is_enabled():
                self.scaler.update(new_scale=max(self.scaler.get_scale()/2,1e-8))
                self.optimizer.zero_grad(set_to_none=True)
                return None
            raise ValueError('Native policy gradient is not finite')
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        return sum(losses), sum(kls), float(norm), sum(distills)
