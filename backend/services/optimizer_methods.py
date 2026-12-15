"""Studio optimizer contracts. Keep imports lightweight for API and export."""
from backend.services.lesson import Guide

METHODS = {
    'galore': ('GaLore AdamW', 'https://arxiv.org/abs/2403.03507', Guide(
        'Gᵣ = G Vᵣ, ΔW = scale · Adam(Gᵣ) Vᵣᵀ',
        ('Keep moments in a smaller gradient subspace. Wide matrices use a left projection.',
         'Моменты хранятся в подпространстве градиента. Для широких матриц проекция выполняется слева.'),
        ('Reduce rank to save state memory. Scale controls the projected update.',
         'Уменьшите ранг для экономии памяти. Масштаб меняет величину проецируемой поправки.'),
        ('Refreshing the SVD costs time and temporary memory. Other weights use AdamW.',
         'Обновление базиса через SVD требует времени и временной памяти. Остальные веса обновляет AdamW.'))),
    'adafactor': ('Adafactor', 'https://arxiv.org/abs/1804.04235', Guide(
        'V̂ ≈ row(V) · col(V) / mean(V)',
        ('Estimate the second moment from row and column means instead of storing a full matrix.',
         'Второй момент оценивается по средним значениям строк и столбцов матрицы.'),
        ('Studio controls the learning rate and schedule. Start with a short warmup.',
         'Скорость обучения задаёт планировщик студии. Начните с короткого разогрева.'),
        ('No first moment here. Compare validation loss at the same token count.',
         'Первый момент здесь отключён. Сравните ошибку на проверке при одинаковом числе токенов.'))),
    'muon': ('Muon + AdamW', 'https://github.com/KellerJordan/Muon', Guide(
        'ΔW ∝ Newton–Schulz(momentum)',
        ('Orthogonalize hidden matrix updates. AdamW handles embeddings and vectors.',
         'Muon ортогонализует поправки скрытых матриц. Эмбеддинги и векторы обновляет AdamW.'),
        ('Set the matrix rate separately from the main AdamW rate.',
         'Настройте шаг для матриц отдельно от основной скорости AdamW.'),
        ('Use full training with trainable hidden layers.',
         'Используйте полное обучение с размороженными скрытыми слоями.'))),
}


def normalize(config):
    name = config.get('optimizer', 'adamw')
    if name != 'galore':
        for key in ('galore_rank', 'galore_gap', 'galore_scale'):
            config.pop(key, None)
    if name != 'muon':
        config.pop('muon_lr', None)
        config.pop('muon_adjust_lr_fn', None)
    if name not in METHODS:
        return
    if (config.get('stage') in ('grpo', 'vlm_grpo') or config.get('training_backend') == 'unsloth'
            or config.get('architecture') == 'blueprint_vlm'):
        raise ValueError(f'{name} requires native LLM or Hugging Face VLM pretraining/SFT')
    if name != 'muon' and config.get('parallel_mode', 'single') != 'single':
        raise ValueError(f'{name} requires single-device training')
    if name != 'adafactor' and (config.get('use_lora') or config.get('tuning_method') in ('lora', 'qlora')):
        raise ValueError(f'{name} requires full training with trainable hidden matrices')
    if config.get('peft_variant') == 'loraplus':
        raise ValueError('LoRA+ requires AdamW')


def measure(optimizer, device):
    """Snapshot at training end, before final export. Avoid cloning optimizer.state_dict()."""
    import torch

    base = getattr(optimizer, 'optimizer', optimizer)
    storages = {}
    for entry in getattr(base, 'state', {}).values():
        if isinstance(entry, dict):
            for value in entry.values():
                if torch.is_tensor(value) and value.layout == torch.strided and not value.is_meta:
                    storage = value.untyped_storage()
                    storages[value.device, storage.data_ptr()] = storage.nbytes()
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None
    return dict(optimizer_state_mib=sum(storages.values()) / 2**20, optimizer_peak_mib=peak)


def comparison(config, metrics):
    import hashlib
    import json
    import math

    def number(key):
        value = metrics.get(key)
        return value if isinstance(value, (int, float)) and math.isfinite(value) else None

    if (not number('optimizer_state_mib') or config.get('resume_from_checkpoint')
            or config.get('optimizer') not in ('adamw', *METHODS)):
        return None
    omit = {'run_id', 'started_at', 'ui_run_dir', 'experiment_name', 'output_dir', 'optimizer',
            'galore_rank', 'galore_gap', 'galore_scale', 'muon_lr', 'muon_adjust_lr_fn'}
    settings = {k: v for k, v in config.items() if k not in omit}
    group = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return dict(group=group, state=number('optimizer_state_mib'), peak=number('optimizer_peak_mib'),
                elapsed=number('elapsed_seconds'), loss=number('current_loss'), validation=number('current_val_loss'))
