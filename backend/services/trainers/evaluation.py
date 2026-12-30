"""Held-out greedy evaluation and rollout diagnostics for native text/vision policies."""
import hashlib
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter


def evaluation_signature(config, payload):
    """Keep earlier checkpoints compatible when evaluation is disabled."""
    # Preserve old checkpoint signatures for unchanged defaults.
    payload.pop('policy_params', None)
    if config.get('policy_params'):
        from backend.services.posttraining import objective
        method = objective(config['grpo_algorithm'])
        actual = method.resolve(config['policy_params'])
        if actual != method.resolve({}):
            payload['policy_params'] = actual
    for key in ('policy_token_budget', 'policy_save_best', 'policy_patience', 'policy_min_delta'):
        payload.pop(key, None)
    if config.get('policy_save_best'):
        payload['policy_save_best'] = True
    if config.get('policy_patience'):
        payload.update(policy_patience=config['policy_patience'], policy_min_delta=config['policy_min_delta'])
    for key in ('val_data_path', 'eval_steps', 'policy_eval_limit', 'policy_eval_threshold'):
        payload.pop(key, None)
    if config.get('val_data_path'):
        path = Path(config['val_data_path'])
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        payload.update(val_data_path=str(path), validation_sha256=digest,
                       policy_eval_limit=config['policy_eval_limit'],
                       policy_eval_threshold=threshold(config))


def comparison_key(payload):
    """Match data, base model, inference settings and reward, excluding optimizer choices."""
    keys = ('validation_sha256', 'dataset_sha256', 'base_model_path', 'model_revision',
            'model_config_sha256', 'seq_len', 'policy_eval_limit', 'policy_eval_threshold', 'grpo_max_new_tokens',
            'grpo_reward_fn', 'grpo_reward_rules', 'grpo_reward_recipe', 'grpo_secondary_reward',
            'reward_recipe_version', 'reward_version', 'recipe_extensions', 'secondary_reward_version',
            'policy_turns', 'vlm_columns', 'min_pixels', 'max_pixels', 'data_base_dir')
    protocol = {key: payload.get(key) for key in keys}
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()


def threshold(config):
    return config['ngu_threshold'] if config['grpo_algorithm'] == 'ngu' else config['policy_eval_threshold']


def prompt_key(example, vision):
    if vision:
        from backend.services.datasets.vision import prompt_and_answer
        messages, _ = prompt_and_answer(example)
    else:
        messages = example['messages']
    inputs = (messages, example.get('image_refs', []))
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()).digest()


def held_out_rows(trainer):
    config = trainer.config
    path = config['val_data_path']
    vision = config['stage'] == 'vlm_grpo'
    if vision:
        dataset = type(trainer.data)(path, field_map=config.get('vlm_columns') or None,
                                     record_limit=config['policy_eval_limit'])
    else:
        from backend.services.datasets.text import load_records
        dataset = load_records(path, trainer.objective.mode, limit=config['policy_eval_limit'])
    size = min(len(dataset), config['policy_eval_limit'])
    if not size:
        raise ValueError('Validation dataset is empty')
    rows = [dataset[i] for i in range(size)]
    keys = {prompt_key(row, vision) for row in rows}
    if len(keys) != size:
        raise ValueError('Duplicate validation prompts. Use distinct examples for evaluation.')
    for i in range(len(trainer.data)):
        if prompt_key(trainer.data[i], vision) in keys:
            raise ValueError(f'Validation prompt overlaps with training example {i + 1}')
    return rows


@contextmanager
def isolated_evaluation(trainer):
    """No mutation of Python, NumPy or model sampling RNG, including on errors."""
    import numpy as np
    torch = trainer.torch
    python_state, numpy_state = random.getstate(), np.random.get_state()
    training = trainer.model.training
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            try:
                yield
            finally:
                trainer._training_mode()
                trainer.model.train(training)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class PolicyEvaluation:
    def _restore_policy_stats(self, state):
        self.policy_stats = state.get('policy_stats', {})
        # Continuing a completed early stop grants a fresh patience window.
        # Mid-run checkpoints preserve the exact count and historical best.
        if self.policy_stats.pop('early_stopped', False):
            self.policy_stats['stalled'] = 0

    def _budget_empty(self):
        budget = self.config.get('policy_token_budget', 0)
        return bool(budget and budget - self.policy_stats.get('tokens', 0) < self.rl.group_size)

    def _stop_for_budget(self):
        if not self._budget_empty():
            return False
        if not self.step:
            raise ValueError('Token budget exhausted without a trainable group')
        self.metrics.update(stop_reason='token_budget', policy_stats=self.policy_stats)
        return True

    def _track_validation(self, point):
        stats, cfg = self.policy_stats, self.config
        value = point['reward']
        if value > stats.get('best', {}).get('reward', -math.inf):
            if cfg.get('policy_save_best'):
                # Keep earlier exports intact, including those referenced by older checkpoints.
                path = Path(cfg['output_dir']) / f'best-step-{self.step}'
                self._save(path, state=False, best=True)
                stats['best_path'] = str(path)
            stats['best'] = point
        patience = cfg.get('policy_patience', 0)
        if patience:
            if value > stats.get('anchor', -math.inf) + cfg['policy_min_delta']:
                stats.update(anchor=value, stalled=0)
            else:
                stats['stalled'] = stats.get('stalled', 0) + 1
            if stats['stalled'] >= patience and self.step < cfg['max_steps']:
                stats['early_stopped'] = True
                self.metrics.update(stop_reason='early_stopping')
                return True
        return False

    def _observe_reward(self, parts):
        # Aggregate directly from the one real reward call, including external scorers.
        key = 'eval_terms' if getattr(self, '_in_validation', False) else 'train_terms'
        terms = self.policy_stats.setdefault(key, {})
        for i, part in enumerate(parts):
            label = f"{i + 1}. {part['id']}"
            value = float(part['contribution'])
            item = terms.setdefault(label, dict(n=0, mean=0., absolute=0., nonzero=0))
            item['n'] += 1
            item['mean'] += (value - item['mean']) / item['n']
            item['absolute'] += (abs(value) - item['absolute']) / item['n']
            item['nonzero'] += int(value != 0)


    def _evaluate(self, force=False):
        config = self.config
        if not config.get('val_data_path'):
            return
        interval = config['eval_steps']
        if not force and (not interval or self.step % interval):
            return
        if hasattr(self, 'signature_payload'):
            self.policy_stats['protocol'] = comparison_key(self.signature_payload)
        history = self.policy_stats.setdefault('history', [])
        if history and history[-1]['step'] == self.step:
            self.metrics.update(policy_stats=self.policy_stats)
            return
        started = perf_counter()
        if not hasattr(self, '_held_out'):
            self._held_out = held_out_rows(self)
        scores, tokens = [], 0
        cases = []
        cutoff = threshold(config)
        self.policy_stats.pop('eval_terms', None)
        self._in_validation = True
        self.metrics.update(policy_evaluating=True, policy_eval_step=self.step)
        try:
            with isolated_evaluation(self):
                for example in self._held_out:
                    self._validation_trace = None
                    score, length = self._collect(validation=example)
                    if not math.isfinite(score):
                        raise ValueError('Validation reward is not finite')
                    scores.append(score)
                    tokens += length
                    label = (example.get('metadata') or {}).get('task_name')
                    cases.append({
                        'task': label.strip()[:80] if isinstance(label, str) else '',
                        'passed': score >= cutoff,
                        'reward': score,
                        'tokens': length,
                        **(self._validation_trace or {}),
                    })
        finally:
            self._in_validation = False
            self._validation_trace = None
            self.metrics.update(policy_evaluating=False)
        # Keep only endpoints. Never re-label a resumed legacy run's next evaluation as its baseline.
        if not history:
            self.policy_stats['baseline_cases'] = cases
        self.policy_stats['latest_cases'] = cases
        point = dict(training_tokens=self.policy_stats.get('tokens', 0), step=self.step, count=len(scores), tokens=tokens, threshold=cutoff,
                     reward=sum(scores) / len(scores), passed=sum(x >= cutoff for x in scores),
                     seconds=round(perf_counter() - started, 3))
        # Reuse the same greedy answers. Bound labels to keep metrics and checkpoints small.
        tasks = {}
        for example, score in zip(self._held_out, scores):
            label = (example.get('metadata') or {}).get('task_name')
            if not isinstance(label, str) or not label.strip():
                continue
            label = label.strip()[:80]
            if label not in tasks and len(tasks) >= 32:
                label = '…'
            tasks.setdefault(label, []).append(score)
        if tasks:
            point['tasks'] = [
                dict(name=name, count=len(values), passed=sum(v >= cutoff for v in values),
                     reward=sum(values) / len(values))
                for name, values in tasks.items()
            ]
        history.append(point)
        if len(history) > 200:
            del history[1]  # Always retain the baseline.
        stop = self._track_validation(point)
        self.metrics.update(policy_stats=self.policy_stats)
        return stop

    def _record_cost(self, scores, completions):
        stats = self.policy_stats
        limit = self._generation_limit()
        stats['budget'] = self.config.get('policy_token_budget', 0)
        stats['groups'] = stats.get('groups', 0) + 1
        stats['responses'] = stats.get('responses', 0) + len(completions)
        stats['tokens'] = stats.get('tokens', 0) + sum(getattr(self, 'turn_lengths', None) or map(len, completions))
        if self.config['grpo_algorithm'] == 'ngu':
            scores = scores >= self.config['ngu_threshold']
        stats['uniform'] = stats.get('uniform', 0) + int(bool((scores == scores[0]).all()))
        stats['at_limit'] = stats.get('at_limit', 0) + sum(len(c) == limit for c in completions)
        self.metrics.metrics['policy_stats'] = stats
