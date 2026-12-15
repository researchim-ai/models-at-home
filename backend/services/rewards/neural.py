"""Portable pairwise text reward head. No executable files or model downloads."""
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

WIDTH, HIDDEN = 68, 16
Scalar = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-50, le=50)]
Vector = Annotated[list[Scalar], Field(min_length=WIDTH, max_length=WIDTH)]


class RewardHead(BaseModel):
    model_config = ConfigDict(extra='forbid')
    version: Literal[1] = 1
    hidden: list[Vector] = Field(min_length=HIDDEN, max_length=HIDDEN)
    bias: list[Scalar] = Field(min_length=HIDDEN, max_length=HIDDEN)
    output: list[Scalar] = Field(min_length=HIDDEN, max_length=HIDDEN)

    def score(self, answer, reference):
        x = features(answer, reference)
        return sum(w * math.tanh(b + sum(a*v for a,v in zip(row, x)))
                   for w,b,row in zip(self.output, self.bias, self.hidden))


def features(answer, reference):
    from collections import Counter
    from zlib import crc32

    def encode(text):
        text = text[:4096].casefold().strip()
        counts = Counter(crc32(text[i:i+3].encode()) % 32 for i in range(len(text)))
        scale = math.sqrt(sum(x*x for x in counts.values())) or 1
        return [counts[i]/scale for i in range(32)]

    a, b = encode(answer), encode(reference)
    shared = [x*y for x,y in zip(a,b)]
    return a + shared + [sum(shared), float(answer.strip()==reference.strip()),
                         min(1.,len(answer)/4096), float(not answer.strip())]


def train_head(pairs, offsets):
    """Fit a tanh MLP on top of fixed rule scores, using training pairs only."""
    import numpy as np
    x = np.asarray([features(text,p.reference) for p in pairs for text in (p.chosen,p.rejected)])
    base = np.asarray(offsets)
    rng = np.random.default_rng(42)
    w = rng.normal(0,.15,(HIDDEN,WIDTH))
    b = np.zeros(HIDDEN)
    v = rng.normal(0,.1,HIDDEN)
    for _ in range(240):
        h = np.tanh(x @ w.T + b)
        diff = base + (h[::2]-h[1::2]) @ v
        grad = -1 / (1 + np.exp(np.clip(diff,-60,60))) / len(pairs)
        dy = np.column_stack((grad,-grad)).reshape(-1)
        dz = dy[:,None] * v * (1-h*h)
        w -= .15 * (dz.T @ x + .01*w)
        b -= .15 * dz.sum(0)
        v -= .15 * (dy @ h + .01*v)
    return RewardHead(hidden=w.tolist(),bias=b.tolist(),output=v.tolist())
