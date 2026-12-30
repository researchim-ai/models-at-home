"""Build disjoint train and evaluation splits from short-answer text examples."""

import hashlib
import json
import random
import subprocess
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path


def arithmetic(i):
    a, b = 13 + i, 7 + i % 13
    correct = (i * 3 + 1) % 4
    choices = ' '.join(f'{letter}) {a * b + (j - correct) * 3}' for j, letter in enumerate('ABCD'))
    return {
        'prompt': f'What is {a} × {b}? {choices} Reply with only the letter A, B, C or D.',
        'answer': 'ABCD'[correct],
    }


def pair(row, line):
    if not isinstance(row, dict) or any(
        row.get(k) for k in ('image', 'images', 'environment', 'policy_tools', 'image_refs')
    ):
        raise ValueError(f'Expected a text question and answer on line {line}')
    if 'prompt' in row:
        values = row['prompt'], row.get('answer', row.get('reference'))
    elif 'instruction' in row and not row.get('input'):
        values = row['instruction'], row.get('output')
    else:
        messages = row.get('messages')
        if (
            not isinstance(messages, list)
            or len(messages) != 2
            or any(
                not isinstance(m, dict) or m.get('role') != role
                for m, role in zip(messages, ('user', 'assistant'), strict=True)
            )
        ):
            raise ValueError(
                f'Expected prompt/answer, instruction/output or a single chat turn on line {line}'
            )
        values = [m.get('content') for m in messages]
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError(f'Empty or non-text prompt/answer on line {line}')
    return tuple(v.strip() for v in values)


@lru_cache(maxsize=4)
def generated(task, count, seed):
    # Keep optional provider imports and RNGs out of the API and training processes.
    script = Path(__file__).resolve().parents[1] / 'environments' / 'short_answers.py'
    try:
        job = subprocess.run(
            [sys.executable, '-I', str(script), task, str(count), str(seed)],
            capture_output=True,
            check=False,
            timeout=45,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError('Reasoning Gym timed out. Try a smaller dataset.') from exc
    if job.returncode:
        raise ValueError(
            job.stderr.decode(errors='replace').strip().splitlines()[-1][:500]
            if job.stderr.strip()
            else 'Reasoning Gym failed'
        )
    result = [json.loads(line) for line in job.stdout.splitlines()]
    if len(result) != count:
        raise ValueError('Incomplete Reasoning Gym dataset')
    return result


def read_data(plan):
    if not plan['dataset_path']:
        if plan['generator'] != 'multiplication':
            return generated(plan['generator'], plan['examples'], plan['seed'])
        return [arithmetic(i) for i in range(plan['examples'])]
    path = Path(plan['dataset_path'])
    if path.suffix.lower() != '.jsonl' or not path.is_file():
        raise ValueError('Select an existing .jsonl file')
    with path.open('rb') as stream:
        raw = stream.read(16 * 1024**2 + 1)
    if len(raw) > 16 * 1024**2:
        raise ValueError('Pipeline input exceeds 16 MiB')
    if hashlib.sha256(raw).hexdigest() != plan['dataset_sha']:
        raise ValueError('Dataset changed. Review the pipeline again.')
    rows = []
    for i, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        if line.strip():
            try:
                rows.append(dict(zip(('prompt', 'answer'), pair(json.loads(line), i), strict=True)))
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid JSON on line {i}') from exc
    return rows


def prepare(plan, folder):
    if plan.get('modality') == 'vlm':
        from .workflow_vision import prepare_vision

        return prepare_vision(plan, folder)
    rows = read_data(plan)
    unique = {}
    for row in rows:
        key = ' '.join(unicodedata.normalize('NFKC', row['prompt']).split())
        if key in unique and unique[key]['answer'] != row['answer']:
            raise ValueError('Conflicting answers to the same question. Fix duplicates before training.')
        unique.setdefault(key, row)
    records = list(unique.values())
    random.Random(plan['seed']).shuffle(records)
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    if plan.get('split_sha', digest) != digest:
        raise ValueError('Generated examples or split changed. Review the pipeline again.')
    count = plan['holdout']
    if count >= len(records):
        raise ValueError('Keep at least one unique training question. Reduce the evaluation split.')
    test, train = records[:count], records[count:]

    def write(name, items):
        with (folder / f'{name}.jsonl').open('w', encoding='utf-8') as stream:
            for item in items:
                print(json.dumps(item, ensure_ascii=False), file=stream)

    folder.mkdir(parents=True, exist_ok=True)
    write('test', test)
    write('grpo', train)
    write(
        'sft',
        (
            {
                'messages': [
                    {'role': 'user', 'content': r['prompt']},
                    {'role': 'assistant', 'content': r['answer']},
                ]
            }
            for r in train
        ),
    )
    return {
        'rows': len(rows),
        'split_sha': digest,
        'removed': len(rows) - len(records),
        'train': len(train),
        'test': len(test),
        'prompt': train[0]['prompt'][:240],
        'answer': train[0]['answer'][:120],
    }
