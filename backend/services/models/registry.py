"""Resolve only known architectures. Loading the catalog does not import Torch."""
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType


@dataclass(frozen=True)
class Architecture:
    id: str
    alias: str
    module: str
    config: str
    model: str

    def load(self):
        module = import_module(self.module)
        return getattr(module, self.config), getattr(module, self.model)


ARCHITECTURES = (
    Architecture('blueprint', 'homellm_blueprint', 'backend.services.blueprint_model', 'StudioBlueprintConfig', 'StudioBlueprintForCausalLM'),
    Architecture('home', 'homellm', 'homellm.models.home_model', 'HomeConfig', 'HomeForCausalLM'),
    Architecture('home_moe', 'homellm_moe', 'homellm.models.home_model_moe', 'HomeMoEConfig', 'HomeMoEForCausalLM'),
    Architecture('gpt2', 'gpt2_home', 'homellm.models.gpt2_model', 'GPT2HomeConfig', 'GPT2HomeForCausalLM'),
)


def index(entries):
    result = {}
    for entry in entries:
        for key in (entry.id, entry.alias):
            if key in result:
                raise ValueError(f'Duplicate architecture: {key}')
            result[key] = entry
    return MappingProxyType(result)


REGISTRY = index(ARCHITECTURES)


def model_classes(kind):
    if kind not in REGISTRY:
        raise ValueError(f'Unknown custom model type: {kind}')
    return REGISTRY[kind].load()
