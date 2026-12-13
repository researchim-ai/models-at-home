"""Worker selection shared by API launches and notebook assembly."""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True)
class Stage:
    kind: str
    worker: str
    implementation: str
    entrypoint: str = ''
    extra_args: tuple[str, ...] = ()
    metrics_arg: bool = True

    @property
    def path(self):
        return Path(__file__).resolve().parents[1] / (self.worker + '.py')

    def command(self, python, run_dir):
        args = [python, str(self.path), *self.extra_args, '--config', str(run_dir / 'config.json')]
        if self.metrics_arg:
            args.extend(['--metrics', str(run_dir / 'metrics.json')])
        return args


STAGES = MappingProxyType({
    'pretrain': Stage('llm', 'text_worker', 'homellm.training.pretrain'),
    'continual_pretrain': Stage('llm', 'text_worker', 'homellm.training.pretrain'),
    'sft': Stage('llm', 'text_worker', 'homellm.training.sft'),
    'grpo': Stage('llm', 'grpo_worker', 'backend.services.llm_native_trainer', metrics_arg=False),
    'vlm_pretrain': Stage('vlm', 'vlm_worker', 'homellm.training.vlm_pretrain', 'run_vlm_pretrain'),
    'vlm_sft': Stage('vlm', 'vlm_worker', 'homellm.training.vlm_sft', 'run_vlm_sft'),
    'vlm_grpo': Stage('vlm', 'vlm_worker', 'backend.services.vlm_grpo', 'run'),
    'vla_sft': Stage('vla', 'vla_worker', 'backend.services.vla_training', extra_args=('--mode', 'train')),
})


def stage_for(kind, name):
    stage = STAGES.get(name)
    if stage is None or stage.kind != kind:
        raise ValueError(f'Unsupported {kind} stage: {name}')
    return stage
