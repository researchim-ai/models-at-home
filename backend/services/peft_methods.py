"""Adapter construction, optimizer groups and rank scheduling shared by LLM and VLM."""
from backend.services.lesson import Guide


METHODS = {
    'lora': ('LoRA', '2106.09685', Guide(
        'ΔW = (α / r) BA',
        ('Freeze base weights and learn a low-rank update.', 'Обучаются две небольшие матрицы поправки к замороженным весам.'),
        ('Start at rank 8.', 'Начните с ранга 8.'),
        ('Compare validation loss at the same token budget.', 'Сравнивайте ошибку на проверке при равном числе токенов.'))),
    'dora': ('DoRA', '2402.09353', Guide(
        'W′ = m · (W + ΔW) / ‖W + ΔW‖',
        ('Learn magnitude and direction separately.', 'Модель отдельно обучает длину и направление векторов весов.'),
        ('Compare against LoRA at equal rank.', 'Сравните с LoRA при одинаковом ранге.'),
        ('Normalization requires extra memory.', 'Для нормализации потребуется дополнительная память.'))),
    'adalora': ('AdaLoRA', '2303.10512', Guide(
        'ΔW ∝ B diag(E) A,  Σ rᵢ → layers × target_r',
        ('Shift rank toward sensitive layers over a fixed step budget.',
         'Ранг перераспределяется в пользу чувствительных слоёв по мере обучения.'),
        ('Try rank 16 with a target average of 8.', 'Попробуйте начальный ранг 16 и средний целевой ранг 8.'),
        ('Use a fixed number of updates. The target is an average across matrices.',
         'Задайте число шагов. Целевой ранг усредняется по матрицам.'))),
    'loraplus': ('LoRA+', '2402.12354', Guide(
        'ηB = λ · ηA',
        ('Train B faster than A using two optimizer groups.', 'Для матрицы B задаётся более высокая скорость обучения, чем для A.'),
        ('Compare multipliers 4 and 16.', 'Сравните множители 4 и 16.'),
        ('Reduce the multiplier if loss spikes.', 'При скачках ошибки уменьшите множитель.'))),
    'rslora': ('rsLoRA', '2312.03732', Guide(
        'ΔW = (α / √r) BA',
        ('Scale updates by the inverse square root of rank.', 'Масштаб поправки обратно пропорционален квадратному корню из ранга.'),
        ('Compare ranks 16 and 64 at fixed alpha.', 'Сравните ранги 16 и 64 при одинаковой альфе.'),
        ('At fixed alpha the update scale exceeds LoRA.', 'При той же альфе масштаб поправки больше, чем у LoRA.'))),
}


def catalog():
    return [dict(id=k,label=name,paper=paper,en=g.localized('en'),ru=g.localized('ru'))
            for k,(name,paper,g) in METHODS.items()]


def normalize(c):
    """Strip inactive controls so old run signatures remain compatible."""
    variant = c.get('peft_variant','lora')
    if variant not in METHODS:
        raise ValueError('Unknown PEFT variant')
    if variant != 'loraplus':
        c.pop('loraplus_ratio',None)
    if variant != 'adalora':
        c.pop('adalora_target_r',None)
    if variant == 'lora':
        c.pop('peft_variant',None)
        return
    if c['stage'] not in ('sft','vlm_sft','grpo','vlm_grpo') or c.get('tuning_method')!='lora':
        raise ValueError('Select LoRA on an SFT or native post-training stage')
    if c.get('architecture')=='blueprint_vlm' or c.get('parallel_mode','single')!='single':
        raise ValueError('Advanced adapters require a single-device Hugging Face model')
    if c.get('training_backend')=='unsloth' and variant!='rslora':
        raise ValueError('Only rsLoRA and standard LoRA are connected to Unsloth')
    if (c.get('llm_grpo_worker_version')==0 and c['stage']=='grpo') or c.get('policy_rollout_gpu') is not None:
        raise ValueError('Use the native single-device policy worker without a separate rollout GPU')
    if variant in ('dora','adalora'):
        c['merge_lora'] = False
    if variant=='loraplus' and c.get('optimizer','adamw') not in ('adamw','adamw_torch','adamw_8bit'):
        raise ValueError('LoRA+ requires AdamW or AdamW 8-bit')
    if variant=='adalora':
        if c['stage'] not in ('sft','vlm_sft') or c.get('max_steps',0)<4:
            raise ValueError('AdaLoRA requires SFT with at least four explicit optimizer steps')
        if c['adalora_target_r']>=c['lora_r']:
            raise ValueError('AdaLoRA target rank must be smaller than the initial rank')
        if c.get('resume_from_checkpoint'):
            raise ValueError('AdaLoRA rank statistics cannot be restored from a standard checkpoint')
        c['liger_fused_ce'] = False
        c['export_on_checkpoint'] = False


def adapter_config(c, model, **kwargs):
    from peft import AdaLoraConfig, LoraConfig
    variant = c.get('peft_variant','lora')
    if variant != 'adalora':
        return LoraConfig(**kwargs, use_dora=variant=='dora', use_rslora=variant=='rslora')

    import torch
    targets = kwargs['target_modules']
    # The allocator expects gradients for every adapted matrix. Exclude frozen vision blocks.
    output = model.get_output_embeddings()
    layers = [name for name, layer in model.named_modules()
              if isinstance(layer,torch.nn.Linear) and layer.weight.requires_grad
              and layer is not output
              and (targets=='all-linear' or any(name==t or name.endswith('.'+t) for t in targets))]
    if not layers:
        raise ValueError('AdaLoRA found no trainable linear targets')
    kwargs['target_modules'] = layers
    steps = c['max_steps']
    return AdaLoraConfig(**kwargs, init_r=kwargs['r'], target_r=c['adalora_target_r'],
                         total_step=steps, tinit=max(1,steps//10), tfinal=max(1,steps//10),
                         deltaT=max(1,steps//100))


def groups(model, c):
    """Keep A and auxiliary tensors at base LR and scale only B, including after scheduling."""
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if c.get('peft_variant')!='loraplus':
        return [p for _,p in named]
    base = [p for n,p in named if '.lora_B.' not in n]
    fast = [p for n,p in named if '.lora_B.' in n]
    if not base or not fast:
        raise ValueError('LoRA+ requires trainable A and B matrices')
    lr = c['learning_rate']
    return [dict(params=base,lr=lr),dict(params=fast,lr=lr*c['loraplus_ratio'])]


def attach_allocator(optimizer, model, c, metrics):
    """Run after a real update, before zero_grad. AMP skipped steps do not fire this hook."""
    if c.get('peft_variant')!='adalora':
        return
    step = 0

    def allocate(opt, args, kwargs):
        nonlocal step
        step += 1
        missing = [n for n,p in model.named_parameters() if '.lora_' in n and p.grad is None]
        if missing:
            raise ValueError('AdaLoRA needs active targets on every step. Missing gradient: '+missing[0])
        model.base_model.update_and_allocate(step)
        pattern = model.peft_config['default'].rank_pattern
        if pattern:
            metrics.update(adalora_active_rank=sum(sum(mask) for mask in pattern.values())/len(pattern),
                           adalora_step=step)

    optimizer.register_step_post_hook(allocate)


def run_summary(config, metrics):
    """Report only recorded measurements. Keep full metric histories out of run lists."""
    import math
    if config.get('stage') not in ('sft','vlm_sft','grpo','vlm_grpo') or config.get('tuning_method')!='lora':
        return None
    if not isinstance(metrics,dict):
        return None

    def number(key):
        value = metrics.get(key)
        return value if isinstance(value,(int,float)) and math.isfinite(value) else None

    variant = config.get('peft_variant','lora')
    return dict(name=METHODS.get(variant,(variant,))[0], trainable=number('trainable_params'),
                loss=number('current_loss'), validation=number('current_val_loss'),
                elapsed=number('elapsed_seconds'), active_rank=number('adalora_active_rank'))
