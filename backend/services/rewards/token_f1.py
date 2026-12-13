"""Partial credit for short answers. Repeated words count up to their reference frequency."""
from collections import Counter

ID = 'token_f1'
LABEL = 'Token F1'
VERSION = 1


def score(answer: str, reference: str) -> float:
    actual = Counter(answer.casefold().split())
    expected = Counter(reference.casefold().split())
    if not expected:
        raise ValueError('Token F1 requires a nonempty reference')
    return 2 * (actual & expected).total() / (actual.total() + expected.total())
