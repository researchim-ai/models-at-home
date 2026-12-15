"""Only import reviewed modules from this package. Never scan user directories."""
from importlib import import_module

ENABLED = (
    'grpo',
    'ngu',
    'dr_grpo',
    'dapo',
    'sdpo',
    'rank_grpo',
    'gspo',
    'sapo',
    'loo_grpo',
    'dpo',
    'ipo',
    'simpo',
    'orpo',
    'online_dpo',
    'seq_kd',
)

MODULES = tuple(import_module(f'.{name}', __name__) for name in ENABLED)
