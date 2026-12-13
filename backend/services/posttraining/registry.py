"""Single source for worker dispatch, UI choices and notebook modules."""
from types import MappingProxyType

from .algorithms import MODULES
from .contract import Objective


def index_modules(modules):
    entries = {}
    for module in modules:
        policy = module.POLICY
        if not isinstance(policy, Objective):
            raise TypeError(f'{module.__name__}.POLICY must be an Objective')
        if policy.id in entries:
            raise ValueError(f'Duplicate post-training objective: {policy.id}')
        entries[policy.id] = module
    return MappingProxyType(entries)


_INDEX = index_modules(MODULES)
REGISTRY = MappingProxyType({key: module.POLICY for key, module in _INDEX.items()})
OBJECTIVES = tuple(REGISTRY.values())


def source_modules():
    """Include the exact allowlist imported by the worker, even in offline notebooks."""
    return tuple(f'{__package__}.{name}' for name in (
        '__init__', 'contract', 'registry', 'algorithms.__init__',
    )) + tuple(module.__name__ for module in _INDEX.values())


def objective_module(name: str) -> str:
    return _INDEX[objective(name).id].__name__


def objective(name: str) -> Objective:
    name = 'dr_grpo' if name == 'drgrpo' else name
    if name not in REGISTRY:
        raise ValueError(f'Unknown post-training objective: {name}')
    return REGISTRY[name]


def catalog():
    return [dict(id=o.id, label=o.label, description=o.description, description_ru=o.description_ru,
                 native_only=o.native_only, version=o.version, base=o.base,
                 text_defaults=dict(grpo_kl_weight=o.text_kl, grpo_clip_eps_high=o.clip_high)) for o in OBJECTIVES]
