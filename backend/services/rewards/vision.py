"""Reference-based scoring for multimodal rollouts."""
from .blend import breakdown
from .registry import validate


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    return '\n'.join(str(item.get('content', '')) for item in completion)


def reward_function(kind, observer=None, *, secondary=None):
    validate('vlm', kind)

    def score(completions, answer, **kwargs):
        results = [
            breakdown('vlm', kind, secondary, completion_text(completion), str(target))['total']
            for completion, target in zip(completions, answer, strict=True)
        ]
        if observer:
            observer(completions, results)
        return results
    score.__name__ = kind
    return score
