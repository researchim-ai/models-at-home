"""One scoring path for interactive examples, text rollouts and VLM rollouts."""
from fractions import Fraction
import json
import math
import re
from xml.etree import ElementTree

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .neural import RewardHead
from .blend import component
from .registry import EXTENSIONS, RULES

VERSION = 1
EXTERNAL = {'semantic', 'judge', 'python_io'}


class Term(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    id: str
    weight: float = Field(ge=-10, le=10)
    param: str = Field(default='', max_length=160)

    @model_validator(mode='after')
    def check(self):
        if self.id not in RULES and self.id not in EXTENSIONS:
            raise ValueError(f'Unknown reward component: {self.id}')
        if self.weight == 0:
            raise ValueError('Remove zero-weight components')
        if self.id == 'length':
            if not self.param.isascii() or not self.param.isdecimal() or not 1 <= int(self.param) <= 100000:
                raise ValueError('Word limit must be between 1 and 100000')
        elif self.id == 'regex':
            import regex
            repeats = re.findall(r'\{(\d*)(?:,(\d*))?\}', self.param)
            if (not self.param.strip() or len(repeats) > 1 or
                    any(int(n or 0) > 256 for pair in repeats for n in pair)):
                raise ValueError('Use at most one counted repetition, with bounds up to 256')
            if '(?R' in self.param or '(?0' in self.param:
                raise ValueError('Provide a bounded pattern')
            try:
                regex.compile(self.param)
            except (regex.error, OverflowError) as exc:
                raise ValueError(str(exc)) from exc
        elif self.id in ('judge', 'semantic'):
            if not self.param.strip():
                raise ValueError('Provide the local model ID')
        elif self.param:
            raise ValueError(f'{self.id} does not accept a parameter')
        return self


class Recipe(BaseModel):
    model_config = ConfigDict(extra='forbid')
    neural: RewardHead | None = Field(default=None, exclude_if=lambda value: value is None)
    terms: list[Term] = Field(min_length=1, max_length=12)

    @model_validator(mode='after')
    def check(self):
        ids = [t.id for t in self.terms]
        if len(set(ids)) != len(ids):
            raise ValueError('Each reward component may occur only once')
        return self


def _number(text):
    value = text.strip().replace('−', '-')
    if len(value) > 100 or not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)', value):
        return None
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def _json(text):
    def reject(value):
        raise ValueError(value)
    return json.loads(text, parse_constant=reject)


def _score(kind, term, answer, reference):
    key = term.id
    if key in EXTENSIONS or key == 'exact_match':
        return component(kind, key, answer, reference)
    if key == 'contains':
        return component('vlm', key, answer, reference)
    if key == 'numeric':
        expected = _number(reference)
        if expected is None:
            raise ValueError('Use a decimal number or fraction as the numeric reference')
        return float(_number(answer) == expected)
    if key == 'length':
        words = len(answer.split())
        return max(0, words - int(term.param)) / max(words, 1)
    if key == 'repetition':
        words = answer.casefold().split()
        pairs = list(zip(words, words[1:]))
        return 1 - len(set(pairs)) / len(pairs) if pairs else 0.
    if key == 'structure':
        match = re.fullmatch(r'\s*<think>([^<]*)</think>\s*<answer>([^<]*)</answer>\s*', answer)
        return float(bool(match and all(group.strip() for group in match.groups())))
    if key == 'regex':
        import regex
        try:
            return float(regex.search(term.param, answer, timeout=.03) is not None)
        except TimeoutError as exc:
            raise ValueError('Pattern exceeded the 30 ms limit') from exc
    if key == 'xml':
        if '<!' in answer:
            return 0.
        try:
            ElementTree.fromstring(answer)
            return 1.
        except (ElementTree.ParseError, ValueError, LookupError):
            return 0.
    if key == 'tool':
        try:
            expected = _json(reference)
        except (ValueError, RecursionError) as exc:
            raise ValueError('Tool reference must be a JSON call') from exc
        if not (isinstance(expected, dict) and isinstance(expected.get('name'), str)
                and expected['name'].strip() and isinstance(expected.get('arguments'), dict)):
            raise ValueError('Expected a tool name and arguments object')
    if key in ('json', 'tool'):
        try:
            value = _json(answer)
        except (ValueError, RecursionError):
            return 0.
        if key == 'json':
            return float(isinstance(value, (dict, list)))
        return float(json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True))
    if key in EXTERNAL:
        from .external import score
        return score(key, term.param, answer, reference)
    raise ValueError(f'Unknown reward: {key}')


def evaluate_recipe(kind, recipe, answer, reference):
    parts = []
    for term in recipe.terms:
        raw = _score(kind, term, answer, reference)
        contribution = raw * term.weight
        if not math.isfinite(contribution):
            raise ValueError(f'{term.id}: nonfinite reward')
        parts.append(dict(id=term.id, score=raw, contribution=contribution))
    if recipe.neural is not None:
        score = recipe.neural.score(answer, reference)
        parts.append(dict(id='Neural RM', score=score, contribution=score))
    return dict(total=math.fsum(item['contribution'] for item in parts), parts=parts)


def inspect_batch(kind, recipe, samples):
    from statistics import fmean, pstdev
    if len(samples) > 8 and any(term.id in EXTERNAL for term in recipe.terms):
        raise ValueError('Use at most 8 examples with Docker or local models')
    rows = []
    for index, sample in enumerate(samples):
        try:
            rows.append(evaluate_recipe(kind, recipe, sample.answer, sample.reference))
        except ValueError as exc:
            raise ValueError(f'#{index+1} · {exc}') from exc
    scores = [row['total'] for row in rows]
    warnings = []
    if len(rows) > 1:
        if max(scores) - min(scores) < 1e-8:
            warnings.append('constant')
        if any(not sample.answer.strip() and score >= max(scores) for sample, score in zip(samples, scores)):
            warnings.append('empty_best')
        if any({-1, 1} <= {int(math.copysign(1, p['contribution'])) for p in row['parts']
                           if p['contribution']} and abs(row['total']) < 1e-8 for row in rows):
            warnings.append('cancel')
    if not any(t.weight > 0 and t.id in {'exact_match','contains','numeric','tool','semantic','judge','python_io', *EXTENSIONS} for t in recipe.terms):
        warnings.append('no_target')
    return dict(rows=rows, mean=fmean(scores), deviation=pstdev(scores), warnings=warnings)
