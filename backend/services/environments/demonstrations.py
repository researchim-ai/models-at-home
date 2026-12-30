"""Derive supervised dialogues only from a freshly generated training split."""

import json
from pathlib import Path

from .online import Episode


def dialogue(row):
    """Replay the prescribed commands. Omit the in-context example and private metadata."""
    episode = Episode({'metadata': row}, row['policy_turn_limit'])
    observation = episode.reset()
    prompt = row['prompt'] + ('\nObservation: ' + observation if observation else '')
    messages = [{'role': 'user', 'content': prompt}]
    calls = []
    commands = row.get('required_calls')
    if not commands and row['task_name'] == 'Warehouse':
        # The original warehouse has exactly one outgoing edge at each nonterminal.
        states = row['environment']['states']
        (aisle,) = states['dock']['actions']
        commands = [('ACT', aisle), ('ACT', 'open')]
    if not commands or len(commands) >= row['policy_turn_limit']:
        raise ValueError(f'No reference trajectory available for {row["task_name"]}')
    for tool, key in commands:
        observation, call = episode.step(tool, key)
        if not call['found']:
            raise ValueError('Reference command failed')
        calls.append(call)
        messages.extend(
            [
                {'role': 'assistant', 'content': f'{tool} {key}'},
                {'role': 'user', 'content': 'Observation: ' + observation},
            ]
        )
    answer = row['answer']
    if not Episode.eligible(row, calls, answer) or answer != observation.split()[-1]:
        raise ValueError('Reference trajectory did not reveal the answer')
    messages.append({'role': 'assistant', 'content': answer})
    return {'messages': messages}


def export_train(train):
    source = Path(train)
    target = source.with_name('demonstrations.jsonl')
    temporary = target.with_suffix('.partial')
    try:
        with source.open(encoding='utf-8') as rows, temporary.open('x', encoding='utf-8') as out:
            for line in rows:
                out.write(json.dumps(dialogue(json.loads(line)), ensure_ascii=False) + '\n')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return str(target)
