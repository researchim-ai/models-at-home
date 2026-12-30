"""Bounded snapshots of native policy updates. Never retain a model, image or autograd graph."""
import logging
import math
import os
from pathlib import Path

from backend.paths import atomic_json

KEEP = 64
ROWS = 16
TOKENS = 24


def snapshots(folder):
    return sorted((int(p.stem) for p in folder.glob('*.json')
                   if p.stem.isascii() and p.stem.isdecimal() and len(p.stem) <= 12
                   and not p.is_symlink() and p.is_file()), reverse=True)


def prompt_text(messages):
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get('role') != 'user':
            continue
        content = message.get('content', '')
        if isinstance(content, list):
            content = ' '.join(x['text'] for x in content if isinstance(x, dict)
                               and x.get('type') == 'text' and isinstance(x.get('text'), str))
        if isinstance(content, str):
            return content[:1024]
    return ''


def group_info(items, scores, version, sampler=None):
    """Keep the original group across split batches and checkpoint/resume."""
    rewards = scores.tolist() if len(scores) <= ROWS else None
    for i, item in enumerate(items):
        item.rollout_info = dict(version=version, position=i, size=len(items), rewards=rewards)
        if sampler is not None:
            logps = sampler[i]
            if (logps is not None and len(logps) == item.action_log_probs.numel()
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in logps)):
                old = item.action_log_probs.float()
                sampled = old.new_tensor(logps)
                item.rollout_info.update(sampler=logps[:TOKENS],
                                         sampler_gap=float((sampled - old).abs()[item.action_mask.bool()].mean()))


def combine_retries(items):
    # NGU replaces the original prompt ID and advantages after a successful retry.
    scores = [float(x.returns) for x in items] if len(items) <= ROWS else None
    for i, item in enumerate(items):
        info = getattr(item, 'rollout_info', None)
        if info is not None:
            info.update(position=i, size=len(items), rewards=scores)


class Inspector:
    """One collector per optimizer attempt. Only successful steps are published."""
    def __init__(self, trainer):
        config = getattr(trainer, 'config', {})
        self.record = config.get('policy_record_observations', False) and config.get('policy_turns', 1) > 1
        self.version = trainer.step
        self.low = 1 - trainer.rl.clip_eps_low
        self.high = 1 + trainer.rl.clip_eps_high
        self.totals = []
        self.previews = []
        self.rows = []
        self.groups = {}
        self.max_age = None
        self.zero_advantages = 0

    def observe(self, item, batch, current, loss, weight, sidecar):
        import torch
        # These are token ratio diagnostics, not the clipping decision of sequence/smooth losses.
        new = current.detach().float().reshape(-1)
        old = batch.action_log_probs.detach().float().reshape(-1)
        mask = batch.action_mask.reshape(-1).bool()
        ratio = (new - old).clamp(-20., 20.).exp()
        outside = ((ratio < self.low) | (ratio > self.high)) & mask
        self.totals.append(torch.stack([mask.sum().float(), outside.sum().float(),
                                        (new-old).abs().masked_fill(~mask, 0).sum(),
                                        loss.detach().float().reshape(()) * weight]))
        meta = getattr(item, 'rollout_info', None) or {}
        version = meta.get('version')
        if version is not None:
            self.max_age = max(self.max_age or 0, self.version - version)
        advantage = float(item.advantages)
        self.zero_advantages += int(advantage == 0.)
        if len(self.rows) >= ROWS:
            return
        self.previews.append(new[:TOKENS].clone())
        key = str(item.prompt_id)
        if key not in self.groups:
            self.groups[key] = dict(prompt=prompt_text(sidecar['prompt']), index=sidecar['index'],
                                    vision=bool(sidecar.get('refs')),
                                    size=meta.get('size'), rewards=meta.get('rewards'))
            prompt = sidecar['prompt']
            if self.record and not sidecar.get('refs') and 0 < len(prompt) <= 32 and all(
                m.get('role') in ('user', 'assistant', 'system') and isinstance(m.get('content'), str)
                for m in prompt
            ) and sum(len(m['content']) for m in prompt) <= 4096:
                self.groups[key]['messages'] = [
                    {'role': m['role'], 'content': m['content']} for m in prompt
                ]
        reference = item.log_probs_ref
        text = item.completion_text or ''
        calls = meta.get('calls', [])
        if not self.record:
            # Pending samples can have been collected before recording was turned off.
            calls = [{k: v for k, v in call.items() if k not in ('observation', 'truncated')}
                     for call in calls]
        self.rows.append(dict(group=key, calls=calls, more_calls=meta.get('more_calls', False), position=meta.get('position'), version=version,
                              reward=float(item.returns), advantage=advantage,
                              text=text[:2048], shortened=len(text)>2048, weight=weight,
                              ids=item.sequences[item.prompt_length:][:TOKENS].tolist(),
                              mask=item.action_mask[:TOKENS].bool().tolist(),
                              old=item.action_log_probs[:TOKENS].float().tolist(),
                              reference=reference[:TOKENS].float().tolist() if reference is not None else None,
                              correction=item.rollout_weights[:TOKENS].tolist() if getattr(item,'rollout_weights',None) is not None else None,
                              sampler=meta.get('sampler'), sampler_gap=meta.get('sampler_gap')))

    def report(self, trainer):
        import torch
        # Transfer once per update, never synchronize once per generated token.
        stats = torch.stack(self.totals).cpu()
        tokens, outside, gap, _ = stats.sum(0).tolist()
        samples = iter(torch.cat(self.previews).cpu().tolist())
        tokenizer = getattr(trainer, 'tokenizer', None) or getattr(getattr(trainer, 'processor', None), 'tokenizer', None)
        for row, (count, out, _, loss) in zip(self.rows, stats.tolist()):
            if tokenizer is not None:
                try:
                    row['pieces'] = [str(x)[:80] for x in tokenizer.convert_ids_to_tokens(row['ids'])]
                except (KeyError, AttributeError, ValueError, TypeError, IndexError, OverflowError):
                    pass  # Some processors expose image IDs outside the text vocabulary.
            if not self.record and row.get('calls'):
                for i, action in enumerate(row['mask']):
                    if not action:
                        row['ids'][i] = -1
                        if 'pieces' in row:
                            row['pieces'][i] = '…'
            row.update(tokens=int(count), outside=int(out), loss=loss,
                       current=[next(samples) for _ in row['ids']])
        return dict(schema=1, step=self.version+1, algorithm=trainer.objective.id,
                    version=self.version, max_age=self.max_age, responses=len(self.totals),
                    zero_advantages=self.zero_advantages,
                    tokens=int(tokens), outside=int(outside), low=self.low, high=self.high,
                    mean_abs_delta=gap/max(tokens, 1), groups=self.groups, rows=self.rows)

    def save(self, trainer):
        folder = Path(trainer.metrics.log_path).parent / 'policy_steps'
        if folder.is_symlink():
            raise ValueError('Refusing to write through a symlink')
        data = self.report(trainer)
        atomic_json(folder / f"{data['step']}.json", data)
        for step in snapshots(folder)[KEEP:]:
            (folder / f'{step}.json').unlink(missing_ok=True)


def enabled(trainer):
    return bool(getattr(getattr(trainer, 'metrics', None), 'log_path', None)
                and os.getenv('MAH_POLICY_INSPECTOR', '1') != '0'
                and not getattr(trainer, '_inspector_failed', False))


def disable(trainer, error):
    trainer._inspector_failed = True
    logging.warning('Policy inspector disabled after %s. Training continues.', type(error).__name__)
