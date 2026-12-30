"""Never Give Up for LLM RL, arXiv:2609.13443, sections 4–5.

The local worker interleaves retry jobs with new prompts. It never mutates
the model concurrently with generate(), including when using Unsloth.
"""
import random
from collections import deque
from dataclasses import dataclass, field

from ..contract import Guide, Objective


def anchored_advantages(success, total):
    """Count expired failures in the baseline, redistribute their mass over live negatives."""
    positive = success.float()
    live = positive.size(-1)
    if not live or total < live:
        raise ValueError('NGU requires a nonempty group and a count covering all live responses')
    count = positive.sum(dim=-1, keepdim=True)
    negative = live - count
    scale = 1 - count / total
    # All-positive groups with only expired negatives have no valid contrast.
    return (negative > 0) * scale * (positive - (1 - positive) * count / negative.clamp_min(1))


def advantages(rewards, rl):
    return anchored_advantages(rewards >= getattr(rl, 'ngu_threshold', .5), rewards.size(-1))


POLICY = Objective(
    'ngu', 'Never Give Up · NGU',
    'Retry unsolved prompts. Use old failures in the baseline and recent responses for gradients.',
    'Повторяет нерешённые задачи. Все попытки влияют на базовую оценку, свежие ответы — на градиент.',
    advantage=advantages, paper='2609.13443',
    example_ru=(
        'После неудачи задача с вероятностью ngu_continue_prob возвращается в очередь до лимита раундов или токенов. '
        'Пусть N — число всех ответов, P — число успехов, M — число свежих ошибок. '
        'Тогда A⁺ = 1 − P/N и A⁻ = −P·A⁺/M. При M = 0 обновление пропускается. '
        'В loss входят свежие ответы с исходными log p. Их возраст ограничен ngu_max_age. '
        'Для [0, 0, 0, 1] преимущество успеха равно 0.75. Если четыре старых ошибки '
        'уже исключены из loss, оно равно 0.875. Оставшиеся ошибки делят −0.875 поровну.'
    ),
    example_rewards=(0.0, 0.0, 0.0, 1.0),
    retry=True, lookup=True,
    guide=Guide(
        formula='A₊ = 1 − successes / attempts',
        use=('For sparse verifiable successes. The threshold converts scores into binary outcomes. Expired failures still count as attempts.',
             'Для редких успехов с проверяемым ответом. Порог превращает оценку в успех или неудачу. Старые ошибки учитываются в числе попыток.'),
        experiment=('One success in four gives 0.75. Add four expired failures to get 0.875 while live failures remain.',
                    'Один успех из четырёх даёт 0.75. Добавьте четыре старые ошибки и получите 0.875 при наличии свежих ошибок.'),
        diagnostic=('Compare recoveries with spent tokens. If retries never succeed, inspect the threshold and retry limit.',
                    'Сравните число решённых при повторе задач с расходом токенов. Без новых успехов проверьте порог и лимит повторов.'),
    ),
)


@dataclass
class Attempt:
    index: int
    rounds: int = 0
    tokens: int = 0
    count: int = 0
    # CPU experiences contain the original behavior log probabilities, never rescored.
    history: list = field(default_factory=list)


class RetryQueue:
    def __init__(self):
        self.waiting = deque()
        self.prefer_retry = False
        self.rounds = self.retries = self.tokens = self.expired = 0
        self.solved = self.recovered = self.exhausted = self.uniform = self.abandoned = 0
        self.last = {}

    def next(self, index, available):
        # Bound host memory and avoid scheduling the same dataset row twice.
        busy = {job.index for job in self.waiting}
        if self.waiting and (self.prefer_retry or not available or index in busy or len(busy) >= 8):
            self.prefer_retry = False
            self.retries += 1
            return self.waiting.popleft()
        self.prefer_retry = bool(self.waiting)
        return Attempt(index)

    def expire(self, job, step, age):
        while job.history and step - job.history[0][0] >= age:
            _, old = job.history.pop(0)
            self.expired += len(old)

    def metrics(self):
        return dict(rounds=self.rounds, retries=self.retries, tokens=self.tokens,
                    solved=self.solved, recovered=self.recovered, exhausted=self.exhausted,
                    uniform=self.uniform, abandoned=self.abandoned, expired=self.expired, waiting=len(self.waiting), **self.last)

    def record(self, trainer, inputs, completions, texts, scores, uid, prompt, refs):
        import torch

        job = trainer.ngu_job
        config = trainer.config
        job.rounds += 1
        self.rounds += 1
        job.count += len(completions)
        tokens = sum(getattr(trainer, 'turn_lengths', None) or map(len, completions))
        job.tokens += tokens
        self.tokens += tokens
        success = scores >= config['ngu_threshold']
        solved = bool(success.any())
        self.last = dict(prompt_index=int(job.index), prompt_rounds=job.rounds,
                         attempts=job.count, prompt_tokens=job.tokens,
                         positives=int(success.sum()), trainable=0)
        if not solved and (job.rounds >= config['ngu_max_rounds'] or
                           config['ngu_token_budget'] - job.tokens < trainer.rl.group_size):
            self.exhausted += 1
            trainer.filtered += 1
            return False, scores
        if not solved and random.random() >= config['ngu_continue_prob']:
            self.abandoned += 1
            trainer.filtered += 1
            return False, scores
        if solved:
            self.solved += 1
            self.recovered += int(job.rounds > 1)
            if success.all() and not job.history:
                self.uniform += 1
                trainer.filtered += 1
                return False, scores

        trainer.profile.phase('score')
        with torch.no_grad():
            current = trainer._score_group(inputs, completions, texts, scores,
                                           torch.zeros_like(scores), uid)
        if not solved:
            job.history.append((trainer.step, current))
            self.waiting.append(job)
            return False, scores

        items = [item for _, group in job.history for item in group] + current
        raw = torch.cat([item.returns for item in items])
        binary = raw >= config['ngu_threshold']
        signal = anchored_advantages(binary, job.count)
        for item, value in zip(items, signal, strict=True):
            item.advantages = value.view(1)
        from backend.services.trainers.inspector import combine_retries
        combine_retries(items)
        trainer.buffer.append_group(items, uid)
        trainer.sidecars[uid] = dict(inputs={k: v.cpu() for k, v in inputs.items()},
                                     index=job.index, prompt=prompt, refs=refs,
                                     reward_std=float(raw.std()))
        self.last.update(trainable=len(items), baseline=float(success.sum()) / job.count)
        return True, scores


def collect_batch(trainer, groups, minimum=0):
    """Fill an update with whole solved groups. No splitting or stale pending tails."""
    import torch

    cfg = trainer.config
    queue = trainer.ngu_queue
    limit = cfg.get('grpo_max_prompts') if cfg['stage'] == 'grpo' else None
    trainer.buffer.clear()
    trainer.sidecars.clear()
    target = max(groups, -(-minimum // trainer.rl.group_size))
    # Fail explicitly on impossible tasks instead of spinning indefinitely.
    budget = target * (1 + trainer.rl.max_refill_rounds) * cfg['ngu_max_rounds']
    for _ in range(budget):
        if trainer._budget_empty():
            break
        available = limit is None or trainer.cursor < limit
        if not available and not queue.waiting:
            break
        pos = trainer.cursor % len(trainer.data)
        index = trainer.order[pos] if limit is not None else pos
        job = queue.next(index, available)
        if not job.rounds:
            trainer.cursor += 1
        queue.expire(job, trainer.step, cfg['ngu_max_age'])
        trainer.ngu_job = job
        try:
            trainer._collect()
        finally:
            trainer.ngu_job = None
        trainer.profile.phase('prepare')
        trainer.metrics.update(ngu=queue.metrics(), generated_groups=trainer.generated,
                               filtered_groups=trainer.filtered, data_cursor=trainer.cursor)
        if len(trainer.sidecars) >= groups and len(trainer.buffer.items) >= minimum:
            break
    if not trainer.buffer.items and not trainer._budget_empty() and (limit is None or trainer.cursor < limit or queue.waiting):
        raise ValueError('NGU: no mixed success/failure group within budget. Check reward, threshold and sampling limits.')
    by_prompt = {uid: [] for uid in trainer.sidecars}
    for item in trainer.buffer.items:
        by_prompt[item.prompt_id].append(item.returns)
    return [torch.cat(values) for values in by_prompt.values()]
