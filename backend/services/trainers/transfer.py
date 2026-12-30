"""Paired, greedy tool-use evaluation outside the training and selection loop."""

import random

from backend.services.environments.online import Episode

from .evaluation import isolated_evaluation

VERSION = 'tool-transfer-v1'


def validate_transfer(config):
    count = config.get('policy_transfer_count', 0)
    if type(count) is not int or not 0 <= count <= 24:
        raise ValueError('Choose 0–24 transfer cases per family')
    if not count:
        return
    if not (
        config.get('stage') == 'grpo'
        and config.get('grpo_algorithm') in ('grpo', 'ngu')
        and config.get('parallel_mode', 'single') == 'single'
        and not (config.get('fp16_pure') and config.get('mixed_precision') == 'fp16')
        and config.get('grpo_reward_fn') == 'exact_match'
        and not config.get('grpo_reward_recipe')
        and not config.get('grpo_secondary_reward')
        # The API expands a single built-in reward before writing the worker config.
        and (
            not config.get('grpo_reward_rules')
            or config['grpo_reward_rules'] == [{'type': 'exact_match'}]
        )
        and config.get('policy_turns', 1) >= 4
        and config.get('grpo_max_new_tokens', 0) >= 128
    ):
        raise ValueError(
            'Transfer needs single-device text GRPO or NGU, Exact Match, ≥4 turns and ≥128 tokens'
        )


def _case(task, prompt, answer, calls, **context):
    metadata = dict(
        task_name=task,
        observation_format='chat',
        policy_turn_limit=4,
        policy_tools=list(dict.fromkeys(t for t, _ in calls)),
        required_calls=calls,
        **context,
    )
    row = {
        'messages': [{'role': 'user', 'content': prompt}],
        'answer': str(answer),
        'metadata': metadata,
    }
    Episode(row, 4)
    return row


def cases(count):
    """Fixed versioned tasks, without demonstrations. No entry in the training registry."""
    for i in range(count):
        rng = random.Random(f'{VERSION}-{i}')
        key, other = rng.sample(range(1000, 9999), 2)
        qty, price = rng.randrange(3, 32), rng.randrange(40, 350)
        product = f'kit{i}x'
        yield _case(
            'catalog',
            f'Quote Q{i}. SEARCH {product} for its item key. LOOKUP that key to read the unit price. '
            f'Use CALC price * {qty}. Send each command alone. Finally give only the total.',
            price * qty,
            [['SEARCH', product], ['LOOKUP', f'P{key}'], ['CALC', f'{price} * {qty}']],
            lookup={f'P{other}': 'other kit 9', f'P{key}': f'{product} unit price {price}'},
        )
        door, code = rng.choice(['alpha', 'beta', 'gamma']), rng.randrange(10000, 100000)
        yield _case(
            'access',
            f'Badge B{i}. Send LOOKUP B{i} to learn the gate name. '
            'Then send ACT followed by that name. Return only the access number. One command per turn.',
            code,
            [['LOOKUP', f'B{i}'], ['ACT', door]],
            lookup={f'B{i}': door},
            environment={
                'start': 'lobby',
                'goal': 'inside',
                'states': {
                    'lobby': {'observation': 'At reception.', 'actions': {door: 'inside'}},
                    'inside': {'observation': f'Access number {code}'},
                },
            },
        )
        left, right = rng.randrange(100, 999), rng.randrange(12, 86)
        expr = f'{left} + {right}'
        yield _case(
            'index',
            f'Archive A{i}. Send CALC {expr}. The result is a record ID. '
            'Send LOOKUP followed by this number. Return only the stored value. One command per turn.',
            key,
            [['CALC', expr], ['LOOKUP', str(left + right)]],
            lookup={str(left + right): str(key), str(left + right + 1): str(other)},
        )


def _measure(trainer, rows, phase):
    # The reward observer normally writes into eval_terms. Isolate that too.
    previous = (
        trainer.policy_stats,
        getattr(trainer, '_in_validation', False),
        getattr(trainer, '_validation_trace', None),
    )
    results = []
    trainer.metrics.update(
        policy_transfer_phase=phase,
        policy_transfer_done=0,
        policy_transfer_total=len(rows),
        policy_eval_step=trainer.step,
    )
    try:
        trainer.policy_stats, trainer._in_validation = {}, True
        with isolated_evaluation(trainer):
            for row in rows:
                trainer._validation_trace = None
                reward, tokens = trainer._collect(validation=row)
                trace = trainer._validation_trace
                if not trace or reward not in (0, 1):
                    raise ValueError('Expected a tool trace and binary transfer score')
                results.append(dict(passed=bool(reward), tokens=tokens, **trace))
                trainer.metrics.update(policy_transfer_done=len(results))
    finally:
        trainer.policy_stats, trainer._in_validation, trainer._validation_trace = previous
        trainer.metrics.update(policy_transfer_phase=None)
    return results


def prepare_transfer(trainer):
    validate_transfer(trainer.config)
    rows = list(cases(trainer.config['policy_transfer_count']))
    prompts = {row['messages'][0]['content'].strip() for row in rows}
    for split in (trainer.data, getattr(trainer, '_held_out', ())):
        if any(
            m['content'].strip() in prompts
            for row in split
            for m in row['messages']
            if m['role'] == 'user'
        ):
            raise ValueError('Transfer prompt found in training or validation data')
    if trainer.step:
        if len(getattr(trainer, '_transfer_baseline', None) or []) != len(rows):
            raise ValueError('Missing transfer baseline in checkpoint')
    else:
        trainer._transfer_baseline = _measure(trainer, rows, 'baseline')
    return rows


def finish_transfer(trainer, rows):
    final = _measure(trainer, rows, 'final')
    pairs = [
        {'task': row['metadata']['task_name'], 'before': before, 'after': after}
        for row, before, after in zip(rows, trainer._transfer_baseline, final, strict=True)
    ]
    trainer.policy_stats['transfer'] = {'version': VERSION, 'step': trainer.step, 'pairs': pairs}
    trainer.metrics.update(policy_stats=trainer.policy_stats)
