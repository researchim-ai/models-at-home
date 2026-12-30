"""Resolve Studio-trained LoRA against the exact local base recorded by the trainer."""

import json
from pathlib import Path

from backend.paths import safe_id


def local_base(root: Path, adapter: Path) -> Path:
    run = adapter.parent
    if adapter.name != 'final_model' or run.parent != (root / 'out').resolve():
        raise ValueError('Select a Studio final LoRA adapter or a full causal LM.')
    config = safe_id(root / '.runs', run.name) / 'config.json'
    if not config.is_file():
        raise ValueError('The original Studio training configuration is missing.')
    trained = json.loads(config.read_text(encoding='utf-8'))
    meta = json.loads((adapter / 'adapter_config.json').read_text(encoding='utf-8'))
    weights = adapter / 'adapter_model.safetensors'
    if (
        trained.get('stage') not in ('sft', 'grpo')
        or Path(trained.get('output_dir', '')).resolve() != run
        or meta.get('peft_type') != 'LORA'
        or meta.get('task_type') != 'CAUSAL_LM'
        or not weights.is_file()
        or weights.is_symlink()
        or not weights.stat().st_size
    ):
        raise ValueError('Select a Studio text LoRA adapter with safetensors weights.')
    base = Path(trained.get('base_model_path') or '')
    if (
        not base.is_absolute()
        or base.resolve() != Path(meta.get('base_model_name_or_path') or '').resolve()
        or not (base / 'config.json').is_file()
        or not any(base.glob('model*.safetensors'))
    ):
        raise ValueError('Restore the original local base model for this adapter.')
    return base.resolve()
