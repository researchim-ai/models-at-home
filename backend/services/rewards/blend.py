"""Pure reference scoring shared by interactive previews and native rollouts."""
from .registry import EXTENSIONS, evaluate, validate


def supports(kind, key):
    return key in EXTENSIONS or key == 'exact_match' or (kind == 'vlm' and key == 'contains')


def validate_blend(kind, primary, secondary):
    for key in (primary, secondary['id']):
        validate(kind, key)
        if not supports(kind, key):
            raise ValueError(f'{key} cannot be mixed with reference rewards')
    if primary == secondary['id']:
        raise ValueError('Select two distinct rewards')
    if type(secondary['percent']) is not int or not 1 <= secondary['percent'] <= 99:
        raise ValueError('Secondary reward weight must be between 1 and 99 percent')


def component(kind, key, answer, reference):
    if not reference.strip():
        raise ValueError('GRPO requires a nonempty reference answer')
    if key in EXTENSIONS:
        return evaluate(key, answer, reference)
    if kind == 'vlm':
        answer = ' '.join(answer.split()).casefold()
        reference = ' '.join(reference.split()).casefold()
        if key == 'contains':
            return float(reference in answer)
    if key != 'exact_match':
        raise ValueError(f'Unsupported reference reward: {key}')
    return float(answer.strip() == reference.strip())


def breakdown(kind, primary, secondary, answer, reference):
    if secondary is not None:
        validate_blend(kind, primary, secondary)
    first = component(kind, primary, answer, reference)
    if secondary is None:
        return dict(primary=first, secondary=None, total=first)
    second = component(kind, secondary['id'], answer, reference)
    weight = secondary['percent'] / 100
    return dict(primary=first, secondary=second, total=first * (1 - weight) + second * weight)
