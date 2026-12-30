"""Shared, offline, short-answer tasks for Environments and LLM pipelines."""

import json
import math
import sys


def verified_examples(task, limit, seed, cancelled=lambda: False):
    try:
        import reasoning_gym
    except ImportError as exc:
        raise ValueError(
            'Reasoning Gym or one of its dependencies is unavailable: '
            + str(exc)
            + '. Install requirements-environments.txt in the backend Python'
        ) from exc
    data = reasoning_gym.create_dataset(task, size=limit, seed=seed)
    for row in data:
        if cancelled():
            break
        score = float(data.score_answer(answer=row['answer'], entry=row))
        if not math.isfinite(score) or score < 0.999:
            raise ValueError('Reasoning Gym rejected its reference answer')
        yield {
            'prompt': row['question'],
            'response': row['answer'],
            'reference_score': score,
            'environment_metadata': {'provider': 'reasoning-gym', 'task': task, 'seed': seed},
        }


if __name__ == '__main__':
    for record in verified_examples(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])):
        print(json.dumps({'prompt': record['prompt'], 'answer': record['response']}))
