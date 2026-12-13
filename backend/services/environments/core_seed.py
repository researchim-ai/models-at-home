"""Control the supported upstream 0.5 RNGs inside one isolated generation worker."""
from contextlib import contextmanager
from datetime import datetime,timezone
import importlib
import random


@contextmanager
def seeded_core(task,seed):
    import numpy as np
    import gramforge
    from faker import Faker
    random.seed(seed);np.random.seed(seed);Faker.seed(seed)
    grammar_rng=random.Random(seed)
    original=gramforge.generate
    module=importlib.import_module(task.__class__.__module__)
    alias=getattr(module,'generate',None)
    def generate(*args,**kwargs):
        # Upstream defaults seed=None, which reseeds Python's global RNG from
        # system entropy. Pass an explicit seed through the public API instead.
        if kwargs.get('seed') is None:kwargs['seed']=grammar_rng.randrange(2**32)
        return original(*args,**kwargs)
    gramforge.generate=generate
    if alias is original:module.generate=generate
    try:yield datetime.now(timezone.utc).date().isoformat()
    finally:
        gramforge.generate=original
        if alias is original:module.generate=alias
