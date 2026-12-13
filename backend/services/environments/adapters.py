"""Public simulation API. Unknown adapters must never initiate HTTP requests."""
from types import MappingProxyType

from .simulation.contract import observation, space, valid_action
from .simulation.grid import Grid
from .simulation.gymnasium import Gym
from .simulation.http import Remote
from .transport import NoRedirect

ADAPTERS = MappingProxyType({'grid': lambda config: Grid(), 'gymnasium': Gym, 'http': Remote})


def create(c):
    name = c['adapter']
    if name not in ADAPTERS:
        raise ValueError(f'Unsupported environment adapter: {name}')
    return ADAPTERS[name](c)
