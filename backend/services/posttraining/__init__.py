"""Public post-training API. Safe to import before Torch and Unsloth."""
from .contract import Objective
from .registry import OBJECTIVES, REGISTRY, catalog, objective, objective_module, source_modules
from .algorithms.rank_grpo import rank_advantage

__all__ = [
    'Objective', 'OBJECTIVES', 'REGISTRY', 'catalog', 'objective',
    'objective_module', 'source_modules', 'rank_advantage',
]
