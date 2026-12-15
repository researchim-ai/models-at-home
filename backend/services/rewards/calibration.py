"""Fit the coefficients of an existing local recipe on preference pairs."""
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .recipe import EXTERNAL, Recipe, evaluate_recipe


class Pair(BaseModel):
    model_config = ConfigDict(extra='forbid')
    chosen: str = Field(max_length=4096)
    rejected: str = Field(max_length=4096)
    reference: str = Field(max_length=4096)
    validation: bool = False


class Calibration(BaseModel):
    mode: Literal['linear','neural'] = 'linear'
    recipe: Recipe
    pairs: list[Pair] = Field(min_length=2, max_length=256)


def fit(kind, request):
    terms = request.recipe.terms
    if request.recipe.neural:
        raise ValueError('Start from the rule weights before fitting a new head')
    if any(t.id in EXTERNAL or t.id == 'regex' for t in terms):
        raise ValueError('Use local rules without regex, model calls or Docker for calibration')
    seen, train, validation = set(), [], []
    for i, pair in enumerate(request.pairs, 1):
        a, b = sorted((pair.chosen.strip(), pair.rejected.strip()))
        key = (pair.reference.strip(), a, b)
        if a == b or key in seen:
            raise ValueError(f'Pair {i}: duplicate, reversed or identical answers')
        seen.add(key)
        def features(answer):
            return [p['score'] for p in evaluate_recipe(kind, request.recipe, answer, pair.reference)['parts']]
        delta = [x-y for x, y in zip(features(pair.chosen), features(pair.rejected))]
        if any(not math.isfinite(x) or abs(x) > 100 for x in delta):
            raise ValueError('Use bounded reward components')
        (validation if pair.validation else train).append(delta)
    if not train or not validation:
        raise ValueError('Provide training pairs and at least one separate validation pair')
    if request.mode == 'neural':
        from .neural import train_head
        def gaps(rows):
            return [math.fsum(d*t.weight for d,t in zip(row, terms)) for row in rows]
        training = [p for p in request.pairs if not p.validation]
        held_out = [p for p in request.pairs if p.validation]
        head = train_head(training, gaps(train))

        def compare(pairs, rows):
            before = gaps(rows)
            after = [base + head.score(p.chosen,p.reference) - head.score(p.rejected,p.reference)
                     for p,base in zip(pairs,before,strict=True)]
            return dict(count=len(rows),before=sum(x>0 for x in before),after=sum(x>0 for x in after),
                        ties=sum(x==0 for x in after),mean_gap=math.fsum(after)/len(rows))
        return dict(recipe=Recipe(terms=terms, neural=head).model_dump(),
                    train=compare(training,train), validation=compare(held_out,validation))
    if not any(any(row) for row in train):
        raise ValueError('Selected rules cannot distinguish any training pair')

    import numpy as np
    x = np.asarray(train, dtype=float)
    initial = np.asarray([t.weight for t in terms])
    weights = initial.copy()
    # Logistic loss on the score gap plus .05 * ||w - initial||².
    # A curvature bound gives a fixed step without tuning on the validation rows.
    step = 1 / (.1 + .25 * np.square(x).sum() / len(x))
    for _ in range(500):
        p = 1 / (1 + np.exp(np.clip(x @ weights, -60, 60)))
        grad = .1 * (weights - initial) - x.T @ p / len(x)
        updated = np.clip(weights - step * grad, -10., 10.)
        change = np.max(np.abs(weights - updated))
        weights = updated
        if change < 1e-8:
            break
    weights = np.round(weights, 6)
    if not weights.any():
        raise ValueError('No nonzero coefficients. Check for contradictory preferences.')
    recipe = Recipe(terms=[t.model_copy(update={'weight': float(w)}) for t,w in zip(terms,weights) if w])

    def summary(rows):
        before, after = np.asarray(rows) @ initial, np.asarray(rows) @ weights
        return dict(count=len(rows), before=int((before>0).sum()), after=int((after>0).sum()),
                    ties=int((after==0).sum()), mean_gap=float(after.mean()))

    return dict(recipe=recipe.model_dump(), train=summary(train), validation=summary(validation))
