"""Reward presets and trusted scalar extensions. Importable before any ML framework."""
import math
import re
from importlib import import_module
from types import MappingProxyType

RULES = {'exact_match', 'contains', 'numeric', 'json', 'xml', 'tool', 'structure',
         'length', 'repetition', 'regex', 'semantic', 'judge', 'python_io'}

BUILTINS = {
    'llm': {'exact_match': 'Exact match', 'math': 'Math correctness', 'format': 'Format (tags)',
            'custom': 'Custom (API: grpo_reward_rules)'},
    'vlm': {'exact_match': 'Exact answer match', 'contains': 'Answer contained in response'},
}


def index(modules):
    result = {}
    for module in modules:
        key = module.ID
        if key in result or key in RULES or any(key in choices for choices in BUILTINS.values()):
            raise ValueError(f'Duplicate reward: {key}')
        if (not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', key) or not callable(module.score)
                or type(module.VERSION) is not int or module.VERSION < 1 or not module.LABEL):
            raise ValueError(f'Invalid reward: {key}')
        result[key] = module
    return MappingProxyType(result)


ENABLED = (
    'token_f1',
)

MODULES = tuple(import_module('.' + name, __package__) for name in ENABLED)
EXTENSIONS = index(MODULES)


def catalog(kind):
    return [dict(id=key, label=label, native_only=False, api_only=key == 'custom')
            for key, label in BUILTINS[kind].items()] + [
        dict(id=key, label=module.LABEL, native_only=True, api_only=False)
        for key, module in EXTENSIONS.items()]


def validate(kind, key):
    if key not in BUILTINS[kind] and key not in EXTENSIONS:
        raise ValueError(f'Unknown {kind} reward: {key}')
    return key


def evaluate(key, answer, reference):
    value = float(EXTENSIONS[key].score(answer, reference))
    if not math.isfinite(value):
        raise ValueError(f'{key}: nonfinite reward')
    return value


def fingerprint(config, payload):
    recipe = config.get('grpo_reward_recipe')
    if recipe:
        from .recipe import VERSION
        payload['grpo_reward_recipe'] = recipe
        payload['reward_recipe_version'] = VERSION
        payload['recipe_extensions'] = {t['id']: EXTENSIONS[t['id']].VERSION
                                        for t in recipe['terms'] if t['id'] in EXTENSIONS}
    else:
        payload.pop('grpo_reward_recipe', None)
    secondary = config.get('grpo_secondary_reward')
    if secondary:
        payload['grpo_secondary_reward'] = secondary
        if secondary['id'] in EXTENSIONS:
            payload['secondary_reward_version'] = EXTENSIONS[secondary['id']].VERSION
    else:
        payload.pop('grpo_secondary_reward', None)  # Preserve older single-reward signatures.
    extension = EXTENSIONS.get(config.get('grpo_reward_fn'))
    if extension:
        payload['reward_version'] = extension.VERSION
